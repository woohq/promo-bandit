#!/bin/sh
# Regenerate every result and figure. Takes about two hours on a laptop.
set -e
cd "$(dirname "$0")"
uv run pytest -q
for s in 01_replication 02_failure 03_estimator 04_policy 05_stress 06_regimes 07_priced 08_scaling 09_predictor 10_movielens; do
  echo "== $s"
  uv run python -u experiments/$s.py > results/$s.log 2>&1
done
