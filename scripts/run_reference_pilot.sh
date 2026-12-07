#!/usr/bin/env bash
set -euo pipefail

output=${1:?Usage: bash scripts/run_reference_pilot.sh NEW_RUN_DIRECTORY [accelerator]}
accelerator=${2:-mps}
mkdir -p "$(dirname "$output")"
mkdir "$output"

for name in e1 js-core js-direct-core js-edge-value js-structural; do
    mkdir "$output/$name"
    variant=$name
    kind=ebt
    if [[ $name == js-direct-core ]]; then
        variant=js-core
        kind=baseline
    fi
    uv run --active --locked graph-ebt train --config configs/joint_structural_pilot.yaml \
        --variant "$variant" --kind "$kind" --validation-only --accelerator "$accelerator" \
        --output "$output/$name" > "$output/$name/train.log" 2>&1
    uv run --active --locked python - "$output/$name" <<'PY'
import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
with (run / "validation_trajectory.csv").open() as handle:
    rows = [r for r in csv.DictReader(handle) if r["requested_budget"] == "True"]
best = max(rows, key=lambda row: (float(row["average_precision"]), -int(row["step"])))
(run / "selection.json").write_text(json.dumps({
    "step": int(best["step"]), "validation_ap": float(best["average_precision"])
}, indent=2))
PY
    uv run --active --locked graph-ebt evaluate --accelerator "$accelerator" --profile \
        --checkpoint "$output/$name/selected.ckpt" --output "$output/$name/test" \
        > "$output/$name/test.log" 2>&1
    printf '%s: test complete\n' "$name"
done
