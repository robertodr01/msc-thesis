# Edge-aware Graph-EBT

See the [alignment audit](ARCHITECTURE_ALIGNMENT_AUDIT.md) and
[analysis notebook](notebooks/edge_aware_ebt_analysis.ipynb).
Use Python 3.12 and the existing uv lockfile from the repository root.

| Arm | Backbone | Aggregation | Coordinate and step size |
|---|---|---|---|
| E0 | Legacy | All valid pairs | Ambient, legacy graph alpha |
| E1 | Joint node/edge | All valid pairs | Same as E0 |
| E2 | Joint node/edge | Unknown pairs | Same as E0 |
| E3 | Joint node/edge | Unknown pairs | Ambient, pair alpha |
| E4 | Joint node/edge | Unknown pairs | Ambient, without RMSNorm or energy scaling |
| E5 | Joint node/edge | Unknown pairs | Logit gradient, legacy graph alpha |

These arms use balanced CE via B2. Passing B0 instead provides the
standard-CE ablation. Width 48 in E1 gives a roughly parameter-matched
control. All pilots use the same seed, data and corruption settings.

```bash
EBT=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
OUT=artifacts/ebt-edge-aware/reproduction
SPLIT=artifacts/ebt-sparse-heldout-calibration/seed-20261222/split.csv
FLAGS=(--s2 --profile A6 --sparse-arm B2 --accelerator mps --ebt "$EBT" --cutoff -0.8816981315612793)

caffeinate -i uv run --locked graph-ebt-aligned train "${FLAGS[@]}" --edge-arm E3 \
  --smoke --output "$OUT/smoke"

caffeinate -i uv run --locked graph-ebt-aligned overfit "${FLAGS[@]}" --edge-arm E3 \
  --overfit-graphs 32 --iterations 100 --output "$OUT/overfit-E3"

caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study --factorial \
  --ebt "$EBT" --split "$SPLIT" --output "$OUT/factorial" \
  --model B0 artifacts/ebt-balanced-extended/B0/checkpoints/last.ckpt \
  --model B2 artifacts/ebt-balanced-extended/B2/checkpoints/last.ckpt

for arm in E0 E1 E2 E3 E4 E5; do
  caffeinate -i uv run --locked graph-ebt-aligned train "${FLAGS[@]}" \
    --edge-arm "$arm" --epochs 2 --output "$OUT/pilot-$arm" || break
done

caffeinate -i uv run --locked graph-ebt-aligned train "${FLAGS[@]}" \
  --edge-arm E1 --edge-width 48 --epochs 2 --output "$OUT/pilot-E1-width48"

for arm in E0 E2; do
  caffeinate -i uv run --locked graph-ebt-aligned train "${FLAGS[@]}" \
    --edge-arm "$arm" --epochs 10 --output "$OUT/confirm-$arm" || break
done

caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study \
  --ebt "$EBT" --split "$SPLIT" --output "$OUT/heldout" --verify --save-trajectories \
  --model E0 "$OUT/confirm-E0/checkpoints/last.ckpt" \
  --model E2 "$OUT/confirm-E2/checkpoints/last.ckpt"

uv run --locked ruff check src/graph-ebt-edge-aware src/graph-ebt-aligned
uv run --locked pytest -q
```

The study defaults to CPU evaluation and keeps the original validation
split. Use repeated model arguments to include all pilots. Optional
pool steps override the calibration-selected refinement budget for a
descriptive diversity curve, with the low-FP cutoff separately fit in
calibration at each step. Validation artifacts do not use test labels.

## Thinking longer and preregistered seed replication

From the repository root on Mac:

```zsh
zsh src/graph-ebt-edge-aware/scripts/thinking_mac.zsh
zsh src/graph-ebt-edge-aware/scripts/confirm_seeds.zsh
# Optional short T0/T1/T2 training-length pilots, after frozen analysis:
zsh src/graph-ebt-edge-aware/scripts/training_length_mac.zsh
```

The first command evaluates frozen checkpoints. The second runs the
50-epoch MPS FP32 confirmation only when launched explicitly. It first
re-evaluates seed 42 with paired bootstrap and then trains the two new
seeds. Provide E0_SEED43 and/or E0_SEED44 as checkpoint paths to reuse
matching 50-epoch controls. Output defaults to a new directory under
artifacts/ebt-edge-aware. EDGE_THINKING_OUT, EDGE_CONFIRM_OUT and
EDGE_LENGTH_OUT override the respective output roots. The confirmation
script writes a notebook copy and per-seed and aggregate CSV tables.
See [protocol and audit](THINKING_LONGER.md).
