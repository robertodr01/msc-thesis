#!/bin/zsh
set -euo pipefail
cd "$(git -C "${0:A:h}" rev-parse --show-toplevel)"
out=${EDGE_LENGTH_OUT:-artifacts/ebt-edge-aware/training-length}
ebt=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
split=artifacts/ebt-sparse-heldout-calibration/seed-20261222/split.csv
for max_steps in 4 8 16; do
  caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 \
    --edge-arm E2 --sparse-arm B2 --accelerator mps --seed 42 --epochs 2 \
    --set "{\"random_steps\":[2,$max_steps]}" --ebt "$ebt" --cutoff -0.8816981315612793 \
    --output "$out/max-$max_steps"
done
uv run --locked python - "$out" <<'PYTHON'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = {}
for steps in (4, 8, 16):
    folder = root / f"max-{steps}"
    data = json.loads((folder / "training_cost.json").read_text())
    with (folder / "trace.jsonl").open() as handle:
        batches = [json.loads(line) for line in handle]
    data["inner_updates"] = sum(len(batch["refinement"]) for batch in batches)
    data["higher_order_updates"] = sum(
        step["higher_order"] for batch in batches for step in batch["refinement"]
    )
    visits = sum(len(batch["graph_ids"]) for batch in batches)
    data["replay_hits"] = sum(batch["replay_hits"] for batch in batches)
    data["replay_fraction"] = data["replay_hits"] / visits
    summary[f"max-{steps}"] = data
(root / "compute_and_replay.json").write_text(json.dumps(summary, indent=2))
PYTHON
caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study --accelerator mps \
  --ebt "$ebt" --split "$split" --output "$out/heldout" \
  --model T0 "$out/max-4/checkpoints/last.ckpt" --model T1 "$out/max-8/checkpoints/last.ckpt" \
  --model T2 "$out/max-16/checkpoints/last.ckpt"
