#!/usr/bin/env bash
set -euo pipefail

reference=${1:?Usage: bash scripts/run_molecular_controls.sh REFERENCE_ROOT OUTPUT_ROOT [accelerator]}
output=${2:?Provide a new output directory}
accelerator=${3:-mps}
mkdir -p "$(dirname "$output")"
mkdir "$output"
for seed in 42 43 44; do
    original="$reference/seed-$seed/js-structural"
    for alpha in 0.25 0.5 1.0 2.0; do
        run="$output/seed-$seed/sweep-$alpha"
        mkdir -p "$run"
        uv run --active --locked graph-ebt evaluate --accelerator "$accelerator" \
            --validation-only --step-size "$alpha" --checkpoint "$original/selected.ckpt" \
            --output "$run" > "$run/run.log" 2>&1
    done
    run="$output/seed-$seed/direct-structural"
    mkdir -p "$run"
    uv run --active --locked graph-ebt train --config "$original/config.yaml" \
        --kind baseline --accelerator "$accelerator" --output "$run" > "$run/run.log" 2>&1
done
