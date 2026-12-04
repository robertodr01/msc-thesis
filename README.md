# Molecular graph refinement on QM9

This thesis prototype compares two ways to score bond edits on corrupted QM9
molecules. A small dense GNN either predicts the change in reconstruction error
(ΔE) or classifies whether the edit is beneficial. Both models see atom identities
and current bonds. The clean molecule provides supervision and evaluation labels.
TorchMolecule supplies the dataset and PyTorch Lightning manages training.

## Code layout

- `data/prepare.py` converts TorchMolecule SMILES to padded graphs and writes the splits.
- `data/loaders.py` loads the shared `atoms`, `current`, `clean` tensor format.
- `edits.py` defines candidates and reconstruction targets.
- `models/edit_model.py` contains the dense scorer and its Lightning losses.
- `train.py` fits models and selects checkpoints by validation loss.
- `evaluate.py` loads checkpoints and measures held-out reconstruction.
- `energy.py` defines the analytical reference. `refinement.py` compares the greedy policies.
- `cli.py` handles arguments and dispatches commands.

## 1. Set up the environment

From the repository root, with Conda and uv installed, run the creation command
once. Dependencies are installed from `uv.lock`.

```bash
conda create --prefix .conda-env python=3.12 -y
conda activate "$PWD/.conda-env"
export VIRTUAL_ENV="$CONDA_PREFIX"
uv sync --active --locked
```

## 2. Run a CPU smoke test

The first preparation downloads QM9 into `data/catalog`. This profile prepares
128 eligible molecules and trains each model for two epochs.

```bash
uv run --active --locked graph-energy prepare --dataset qm9 --limit 128 --seed 42
uv run --active --locked graph-energy train --objective reconstruction --accelerator cpu --epochs 2
uv run --active --locked graph-energy evaluate --objective reconstruction --accelerator cpu
```

## 3. Run Stage 1 on full QM9

Prepare all eligible molecules with up to nine heavy atoms and scaffold-based
train, validation and test splits. Corruption is set to 15% per eligible pair.

```bash
uv run --active --locked graph-energy prepare \
  --dataset qm9 --limit 0 --max-nodes 9 --corruption 0.15 --seed 42 \
  --data data/qm9-stage1-full

caffeinate -dimsu uv run --active --locked graph-energy train \
  --objective reconstruction --accelerator mps --epochs 100 --patience 10 --seed 42 \
  --data data/qm9-stage1-full --output artifacts/qm9-stage1-full-early-stop

uv run --active --locked graph-energy evaluate \
  --objective reconstruction --accelerator mps \
  --data data/qm9-stage1-full --output artifacts/qm9-stage1-full-early-stop
```

On other platforms, omit `caffeinate -dimsu` and use `--accelerator auto` or
`--accelerator cpu`. The run saves `delta.ckpt` and `direct.ckpt` under the
output directory. Each model selects its checkpoint by its own validation loss
and stops after ten validation checks without improvement. Evaluation prints
PR-AUC (average precision), F1 at the zero threshold, the proportion of
improvable graphs whose first-ranked edit is beneficial, and mean first-edit
regret across graphs with valid candidates.

Select another compatible TorchMolecule dataset with `prepare --dataset NAME
--max-nodes N --data PATH`. Training reads that same prepared tensor format.

## 4. Run the analytical refinement smoke experiment

This uses the data prepared in section 2 and writes a separate checkpoint.

```bash
uv run --active --locked graph-energy train \
  --objective analytical --accelerator mps --epochs 30 \
  --data data/qm9-smoke --output artifacts/qm9-analytical-smoke
uv run --active --locked graph-energy evaluate \
  --objective analytical --accelerator mps --top-k 5 --max-steps 12 \
  --data data/qm9-smoke --output artifacts/qm9-analytical-smoke
```

The teacher penalizes squared excess bond valence and isolated heavy atoms.
This graph heuristic does not enforce global connectivity or molecular validity.
Evaluation compares predicted and exhaustive greedy refinement using the same
negative-score stopping rule and edit budget. It also compares a hybrid that
checks the exact ΔE of the top five predictions before committing an edit.
Use `--top-k` to change the shortlist size. Per-graph records, including the
terminal decision, are saved to `refinement_diagnostics.csv` under `--output`.
Diagnostics evaluate all exact differences even for the hybrid to measure
regret and false stops. This evaluation is for quality analysis. Synchronized
timing is pending.

## 5. Run software tests

```bash
uv run --active --locked ruff check .
uv run --active --locked pytest -q
```

The software tests cover candidate masks, first-edit metrics, exact energy
differences and refinement diagnostics. They use small tensors and require
neither a dataset download nor a GPU.
