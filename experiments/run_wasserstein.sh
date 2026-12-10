#!/usr/bin/env bash
# Runs the Wasserstein check for seeds 0-4, two seeds at a time (2 threads each).
set -e
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONPATH=src
run() { for s in "$@"; do $PY -m nids.wasserstein_check data/processed/features experiments/runs experiments/wasserstein --seed "$s" --threads 2; done; }
run 0 2 4 > experiments/wasserstein_a.log 2>&1 &
run 1 3 > experiments/wasserstein_b.log 2>&1 &
wait
