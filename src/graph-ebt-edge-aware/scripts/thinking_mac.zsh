#!/bin/zsh
set -euo pipefail
cd "$(git -C "${0:A:h}" rev-parse --show-toplevel)"
root=artifacts/ebt-edge-aware
out=${EDGE_THINKING_OUT:-"$root/thinking-reproduction"}
ebt=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
split=artifacts/ebt-sparse-heldout-calibration/seed-20261222/split.csv
e2="$root/mac-extension-2/E2-to-50/checkpoints/last.ckpt"
control=artifacts/ebt-balanced-extended/B2/checkpoints/last.ckpt
base=(--accelerator mps --ebt "$ebt" --split "$split" --model E0 "$control" --model E2 "$e2")
caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study "${base[@]}" \
  --thinking --output "$out/sweep"
# Computation-matched comparison points in verification.csv:
# 16 x 1, 8 x 2, 4 x 4, 2 x 8, 1 x 16 inner updates.
caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study "${base[@]}" \
  --verify --pool-steps 1 2 4 8 16 --output "$out/best-of"
