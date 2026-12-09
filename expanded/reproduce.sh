#!/usr/bin/env bash
# Exact reproduction commands for the expanded surrogate experiment.
#
# Run from the project root:  bash expanded/reproduce.sh
# Every step is idempotent: completed shards and completed epochs are reused.
set -euo pipefail

PY=./.venv/Scripts/python.exe

echo "== 1. preliminary cost benchmark (workers 1..10) =="
$PY -m expanded.bench_gen

echo "== 2. progressive generation (resumable; stages are prefixes) =="
$PY -m expanded.generate --target 20000  --workers 8
$PY -m expanded.generate --target 50000  --workers 8
$PY -m expanded.generate --target 100000 --workers 8

echo "== 3. verify dimensions, ranges, masks, splits, duplicates =="
$PY -m expanded.generate --target 100000 --verify-only

echo "== 4. thread / batch / architecture throughput benchmark =="
$PY -m expanded.bench_train

echo "== 5. architecture comparison on 20k scenarios (validation only) =="
for arch in baseline_fcn light_unet dilated_residual_cnn; do
  $PY -m expanded.train --arch "$arch" --train-rows 20000 --epochs 25 \
      --patience 7 --threads 8 --tag "arch20k_$arch"
done

echo "== 6. dataset scaling study (5k / 20k / 50k / 100k) =="
for rows in 5000 20000 50000; do
  $PY -m expanded.train --arch baseline_fcn --train-rows "$rows" --epochs 25 \
      --patience 7 --threads 8 --tag "scaling_$rows"
done
$PY -m expanded.train --arch baseline_fcn --train-rows 100000 --epochs 45 \
    --patience 10 --threads 8 --tag scaling_100000

echo "== 6b. extended 5k run, to separate step budget from data ceiling =="
$PY -m expanded.train --arch baseline_fcn --train-rows 5000 --epochs 120 \
    --patience 15 --threads 8 --tag scaling_5000_ext

echo "== 7. held-out evaluation, baselines, V1 comparison, latency, heatmaps =="
$PY -m expanded.evaluate \
    --checkpoint models/expanded/scaling_100000_best.pth --tag final

echo "== 8. figures and report tables =="
$PY -m expanded.figures
$PY -m expanded.report

echo "== 9. application regression tests (must stay green) =="
$PY -m pytest tests -q
