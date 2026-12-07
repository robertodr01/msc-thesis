#!/usr/bin/env bash
set -euo pipefail

output=${1:?Usage: bash scripts/run_joint_pilot.sh RUN_DIRECTORY [accelerator] [--resume]}
accelerator=${2:-mps}
mkdir -p "$(dirname "$output")"
if [[ ${3:-} == --resume ]]; then
    [[ -d $output ]]
else
    mkdir "$output"
fi
for name in e1 edge-values js-full joint-direct; do
    if [[ -f $output/$name/validation_trajectory.csv && -f $output/$name/selected.ckpt ]]; then
        printf '%s: reusing completed validation\n' "$name"
        continue
    fi
    mkdir -p "$output/$name"
    variant=$name
    kind=ebt
    if [[ $name == joint-direct ]]; then
        variant=js-full
        kind=baseline
    fi
    uv run --active --locked graph-ebt train --config configs/joint_structural_pilot.yaml \
        --variant "$variant" --kind "$kind" --validation-only --accelerator "$accelerator" \
        --output "$output/$name" > "$output/$name/train.log" 2>&1
    printf '%s: validation complete\n' "$name"
done

uv run --active --locked python - "$output" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
selected = {}
for run in sorted(path for path in root.iterdir() if path.is_dir()):
    with (run / "validation_trajectory.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r["requested_budget"] == "True"]
    best = max(rows, key=lambda row: (float(row["average_precision"]), -int(row["step"])))
    selected[run.name] = {"step": int(best["step"]), "validation_ap": float(best["average_precision"])}
(root / "selection.json").write_text(json.dumps(selected, indent=2))
PY

for name in e1 edge-values js-full joint-direct; do
    if [[ -f $output/$name/test/trajectory.csv && -f $output/$name/test/molecule_0.png ]]; then
        printf '%s: reusing completed test\n' "$name"
        continue
    fi
    uv run --active --locked graph-ebt evaluate --accelerator "$accelerator" --profile \
        --checkpoint "$output/$name/selected.ckpt" --output "$output/$name/test" \
        > "$output/$name/test.log" 2>&1
    printf '%s: test complete\n' "$name"
done
