#!/bin/zsh
set -euo pipefail

cd "$(git -C "${0:A:h}" rev-parse --show-toplevel)"
root=artifacts/ebt-edge-aware
out=${EDGE_OUT:-"$root/mac-extension"}
ebt=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
split=artifacts/ebt-sparse-heldout-calibration/seed-20261222/split.csv
e2_10="$root/confirm-E2/checkpoints/last.ckpt"
e0_10="$root/confirm-E0/checkpoints/last.ckpt"
b2_10=artifacts/ebt-sparse-alignment/mac-10ep-B2/checkpoints/last.ckpt
e0_50=artifacts/ebt-balanced-extended/B2/checkpoints/last.ckpt
e2_50="$out/E2-to-50/checkpoints/last.ckpt"
e3_10="$out/E3-10/checkpoints/last.ckpt"

for input in "$ebt" "$split" "$e2_10" "$e0_10" "$b2_10" "$e0_50"; do
  [[ -f "$input" ]] || { print -u2 "File mancante: $input"; exit 1; }
done
[[ ! -e "$out" ]] || { print -u2 "Output già esistente: $out. Imposta EDGE_OUT su una nuova directory."; exit 1; }

caffeinate -i uv run --locked python - "$e2_10" "$e0_10" "$b2_10" "$e0_50" <<'PY'
import sys
import torch
from graph_ebt_aligned.training import read_aligned_checkpoint

edge, e0, b2, b2_final = map(read_aligned_checkpoint, sys.argv[1:])
def configuration(checkpoint):
    h = checkpoint["hyper_parameters"]
    p = h["provenance"]
    return (h["model"], {"alpha_scope": "graph"} | h["spec"], h["seed"],
            h["training"], p["config"]["data"], p["arguments"].get("fixed_corruption", False))

assert configuration(e0) == configuration(b2) == configuration(b2_final)
assert e0["state_dict"].keys() == b2["state_dict"].keys()
assert all(torch.equal(value, b2["state_dict"][key]) for key, value in e0["state_dict"].items())
assert (edge["epoch"], edge["global_step"]) == (9, 2500)
assert b2_final["global_step"] == 12500
assert edge["optimizer_states"] and edge["lr_schedulers"] == []
assert edge["aligned_train_rng"].numel() and len(edge["aligned_replay"]["items"]) == 32768
print("Preflight superato: checkpoint E2 completo, B2 verificato come controllo E0.")
PY

common=(--s2 --profile A6 --sparse-arm B2 --accelerator mps --seed 42
        --ebt "$ebt" --cutoff -0.8816981315612793)

caffeinate -i uv run --locked graph-ebt-aligned train "${common[@]}" \
  --edge-arm E2 --epochs 50 --resume "$e2_10" --output "$out/E2-to-50"

caffeinate -i uv run --locked python - "$e2_50" "$out/E2-to-50/resume_trace.jsonl" <<'PY'
import json
import sys
from pathlib import Path
from graph_ebt_aligned.training import read_aligned_checkpoint

checkpoint = read_aligned_checkpoint(sys.argv[1])
with Path(sys.argv[2]).open() as handle:
    first = json.loads(handle.readline())
assert (first["epoch"], first["batch"]) == (10, 2500)
assert (checkpoint["epoch"], checkpoint["global_step"]) == (49, 12500)
assert checkpoint["aligned_replay"]["clock"] == 12500
assert len(checkpoint["aligned_replay"]["items"]) == 32768
assert checkpoint["aligned_train_rng"].numel()
assert checkpoint["lr_schedulers"] == []
optimizer = checkpoint["optimizer_states"][0]
assert {int(s["step"]) for s in optimizer["state"].values() if "step" in s} == {12500}
print("Ripresa verificata: AdamW a 12500 step, RNG e replay salvati.")
PY

caffeinate -i uv run --locked graph-ebt-aligned train "${common[@]}" \
  --edge-arm E3 --epochs 10 --output "$out/E3-10"

evaluation=(--ebt "$ebt" --split "$split" --accelerator mps --verify)
caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study "${evaluation[@]}" \
  --save-trajectories --model E0 "$e0_10" --model E2 "$e2_10" --model E3 "$e3_10" \
  --output "$out/heldout-10"
caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study "${evaluation[@]}" \
  --save-trajectories --model E0 "$e0_50" --model E2 "$e2_50" --output "$out/heldout-50"
caffeinate -i uv run --locked python -m graph_ebt_edge_aware.study "${evaluation[@]}" \
  --pool-steps 1 4 16 --model E2 "$e2_10" --model E3 "$e3_10" --output "$out/diversity-10"

MPLBACKEND=Agg caffeinate -i uv run --locked python - "$out" <<'PY'
import json
import os
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
notebook = Path("src/graph-ebt-edge-aware/notebooks/edge_aware_ebt_analysis.ipynb")
original = notebook.read_text()
root = Path("artifacts/ebt-edge-aware").resolve()
for epoch in (10, 50):
    doc = json.loads(original)
    namespace = {}
    for i, cell in enumerate(doc["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        code = "".join(cell["source"])
        path = os.path.relpath(out / f"heldout-{epoch}", root)
        code = code.replace('"heldout-confirmation"', repr(path))
        code = code.replace('"diversity-E3"', repr(os.path.relpath(out / "diversity-10", root)))
        code = code.replace('figures = root / "figures"',
                            f"figures = Path({str(out / f'figures-{epoch}')!r})")
        cell["source"] = code.splitlines(keepends=True)
        exec(compile(code, f"{notebook}:cell {i}", "exec"), namespace)
    (out / f"edge_aware_ebt_analysis_{epoch}ep.ipynb").write_text(json.dumps(doc, indent=1) + "\n")
PY

print "Run e valutazioni completate: $out"
