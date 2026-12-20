#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ( "$1" != pilot && "$1" != full ) ]]; then
  echo "Usage: bash scripts/run_gradient_matching.sh {pilot|full} CAMPAIGN_DIRECTORY" >&2
  exit 2
fi

stage=$1
campaign=$2
accelerator=${GM_ACCELERATOR:-mps}
methods=(transport residual ebt-transport ebt-residual)
weights=(0.01 0.1 1.0)

run() {
  local output=$1 experiment=$2 weight=$3
  if [[ -f "$output/summary.json" ]]; then
    printf 'Already complete: %s\n' "$output"
    return
  fi
  printf '\n%s | seed %s | lambda %s | %s epochs\n' "$experiment" "$seed" "$weight" "$epochs"
  uv run --active --locked python -m graph_ebt_gm.training \
    --accelerator "$accelerator" --experiment "$experiment" \
    --seed "$seed" --samples "$samples" --epochs "$epochs" --train-steps 3 \
    --lambda-gm "$weight" --landscape --output "$output"
}

if [[ "$stage" == pilot ]]; then
  seed=42 samples=1000 epochs=20
  for method in prior ebt direct; do
    run "$campaign/pilot/$method" "$method" 0
  done
  for method in "${methods[@]}"; do
    for weight in "${weights[@]}"; do
      run "$campaign/pilot/$method-lambda-$weight" "$method" "$weight"
    done
  done
  exit
fi

# Freeze each variant's lambda and thinking budget using the pilot validation AP.
mkdir -p "$campaign"
selection="$campaign/selection.tsv"
if [[ ! -f "$selection" ]]; then
  selected=$(uv run --active --locked python - "$campaign/pilot" "${methods[@]}" <<'PY'
import json
import sys
from pathlib import Path

pilot = Path(sys.argv[1])
for method in sys.argv[2:]:
    results = []
    for weight in ("0.01", "0.1", "1.0"):
        path = pilot / f"{method}-lambda-{weight}" / "summary.json"
        if not path.is_file():
            raise SystemExit(f"Run the pilot first. Missing {path}")
        best = json.loads(path.read_text())["best_validation"]
        results.append((best["ap"], -best["step"], weight))
    ap, negative_step, weight = max(results, key=lambda row: (row[0], row[1], -float(row[2])))
    print(f"{method}\t{weight}\t{-negative_step}\t{ap}")
PY
)
  printf '%s\n' "$selected" > "$selection"
fi

samples=0 epochs=100
for seed in 42 43 44; do
  for method in prior ebt direct; do
    run "$campaign/qm9-all-100ep/seed-$seed/$method" "$method" 0
  done
  while IFS=$'\t' read -r method weight step ap; do
    run "$campaign/qm9-all-100ep/seed-$seed/$method" "$method" "$weight"
  done < "$selection"
done
