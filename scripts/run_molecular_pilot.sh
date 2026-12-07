#!/usr/bin/env bash
set -euo pipefail

output=${1:?Usage: bash scripts/run_molecular_pilot.sh NEW_RUN_DIRECTORY [accelerator]}
accelerator=${2:-mps}
reference=${MOLECULAR_M0_REFERENCE:-artifacts/graph-ebt/reference-pilot-20261207-133054/js-structural}
samples=${MOLECULAR_SAMPLES:-1000}
epochs=${MOLECULAR_EPOCHS:-20}
seed=${MOLECULAR_SEED:-42}
mkdir -p "$(dirname "$output")"
mkdir "$output"
for name in m0 m0-direct m1 m1-direct m2 m2-direct m2-prior; do
    run="$output/$name"
    mkdir "$run"
    uv run --active --locked python - "$name" "$run/input.yaml" "$samples" "$epochs" "$seed" <<'PY'
import sys
from pathlib import Path

import yaml

name, path, samples, epochs, seed = sys.argv[1:]
cfg = yaml.safe_load(Path("configs/joint_structural_pilot.yaml").read_text())
cfg["seed"] = int(seed)
cfg["data"]["max_samples"] = int(samples)
cfg["training"]["max_epochs"] = int(epochs)
cfg["task"] = {
    "representation": "binary" if name.startswith("m0") else "bond_types",
    "prediction": "categorical" if name.startswith("m2") else "binary",
}
if name == "m2-prior":
    cfg["refinement"]["initialization"] = "training_prior"
Path(path).write_text(yaml.safe_dump(cfg))
PY
    kind=ebt
    if [[ $name == *-direct ]]; then kind=baseline; fi
    if [[ $name == m0 && -f $reference/selected.ckpt ]] && uv run --active --locked \
        python - "$run/input.yaml" "$reference/config.yaml" <<'PY'
import sys
from pathlib import Path
import yaml
from graph_energy.models.selection import model_options

current, old = [yaml.safe_load(Path(path).read_text()) for path in sys.argv[1:]]
current["model"].update(model_options("js-structural"))
raise SystemExit(not all(current[key] == old[key] for key in
                         ("seed", "data", "training", "refinement", "model")))
PY
    then
        cp "$reference/selected.ckpt" "$reference/training_profile.json" "$run/"
        printf '%s\n' "$reference/selected.ckpt" > "$run/checkpoint_source.txt"
        uv run --active --locked graph-ebt evaluate --validation-only \
            --checkpoint "$run/selected.ckpt" --accelerator "$accelerator" --output "$run" \
            > "$run/train.log" 2>&1
    else
        uv run --active --locked graph-ebt train --config "$run/input.yaml" \
            --variant js-structural --kind "$kind" --validation-only --accelerator "$accelerator" \
            --output "$run" > "$run/train.log" 2>&1
    fi
    uv run --active --locked python - "$run" <<'PY'
import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
with (run / "validation_trajectory.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["requested_budget"] == "True"]
row = max(rows, key=lambda r: (float(r["average_precision"]), -int(r["step"])))
(run / "selection.json").write_text(json.dumps({
    "step": int(row["step"]), "validation_ap": float(row["average_precision"]),
}, indent=2))
PY
    uv run --active --locked graph-ebt evaluate --accelerator "$accelerator" --profile \
        --checkpoint "$run/selected.ckpt" --output "$run/test" > "$run/test.log" 2>&1
    printf '%s: test complete\n' "$name"
done

uv run --active --locked python -m graph_energy.molecular_reconstruction \
    --checkpoint "$output/m2/selected.ckpt" --accelerator "$accelerator" \
    --output "$output/m3" --rates 0.1 0.2 0.4 0.6 --steps 0 1 3 8 --restarts 1 2 4 --limit 24 \
    > "$output/m3-random.log" 2>&1
uv run --active --locked python -m graph_energy.molecular_reconstruction \
    --checkpoint "$output/m2/selected.ckpt" --accelerator "$accelerator" \
    --output "$output/m3" --protocol substructure --rates 0.4 --steps 0 1 3 8 \
    --restarts 1 2 4 --limit 24 > "$output/m3-substructure.log" 2>&1
uv run --active --locked python -m graph_energy.molecular_reconstruction \
    --checkpoint "$output/m2/selected.ckpt" --accelerator "$accelerator" \
    --output "$output/m3-prior" --initialization training_prior --rates 0.2 --steps 0 1 3 8 \
    --restarts 1 2 4 --limit 24 > "$output/m3-prior.log" 2>&1
