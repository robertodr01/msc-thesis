#!/bin/zsh
set -euo pipefail
cd "$(git -C "${0:A:h}" rev-parse --show-toplevel)"
root=artifacts/ebt-edge-aware
out=${EDGE_CONFIRM_OUT:-"$root/seed-confirmation"}
ebt=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
split=artifacts/ebt-sparse-heldout-calibration/seed-20261222/split.csv
reference_e0=artifacts/ebt-balanced-extended/B2/checkpoints/last.ckpt
reference_e2="$root/mac-extension-2/E2-to-50/checkpoints/last.ckpt"
[[ ! -e "$out" ]] || { print -u2 "Output già esistente: $out"; exit 1; }

check_checkpoint() {
  caffeinate -i uv run --locked python - "$@" <<'PY'
import sys
from graph_ebt_aligned.training import read_aligned_checkpoint

reference, candidate = map(read_aligned_checkpoint, sys.argv[1:3])
seed = int(sys.argv[3])
a, b = [c["hyper_parameters"] for c in (reference, candidate)]
for key in ("model", "training"):
    assert a[key] == b[key], key
assert ({"alpha_scope": "graph"} | a["spec"]) == ({"alpha_scope": "graph"} | b["spec"])
assert a["provenance"]["config"]["data"] == b["provenance"]["config"]["data"]
for h in (a, b):
    assert not h["provenance"]["arguments"].get("fixed_corruption")
assert b["seed"] == seed and candidate["global_step"] == 12500 and candidate["epoch"] == 49
assert not candidate["lr_schedulers"]
assert candidate["optimizer_states"][0]["param_groups"][0]["lr"] == 1e-4
print(f"Verified seed {seed}: {sys.argv[2]}")
PY
}

evaluate() {
  caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study \
    --ebt "$ebt" --accelerator mps --verify --paired-bootstrap "$@"
}

check_checkpoint "$reference_e0" "$reference_e0" 42
check_checkpoint "$reference_e2" "$reference_e2" 42
evaluate --seed 42 --split "$split" --model E0 "$reference_e0" \
  --model E2 "$reference_e2" --output "$out/seed-42"

for seed in 43 44; do
  common=(--s2 --profile A6 --sparse-arm B2 --accelerator mps --seed "$seed"
          --ebt "$ebt" --cutoff -0.8816981315612793 --epochs 50)
  control=""
  if [[ "$seed" == 43 ]]; then control=${E0_SEED43:-}; else control=${E0_SEED44:-}; fi
  if [[ -z "$control" ]]; then
    caffeinate -i uv run --locked graph-ebt-aligned train "${common[@]}" \
      --edge-arm E0 --output "$out/E0-$seed"
    control="$out/E0-$seed/checkpoints/last.ckpt"
  fi
  check_checkpoint "$reference_e0" "$control" "$seed"
  caffeinate -i uv run --locked graph-ebt-aligned train "${common[@]}" \
    --edge-arm E2 --output "$out/E2-$seed"
  edge="$out/E2-$seed/checkpoints/last.ckpt"
  check_checkpoint "$reference_e2" "$edge" "$seed"
  evaluate --seed "$seed" --model E0 "$control" --model E2 "$edge" --output "$out/seed-$seed"
done
MPLBACKEND=Agg caffeinate -i uv run --locked python -m graph_ebt_edge_aware.seed_summary "$out"
