# Graph-EBT on QM9

Can gradient descent on a learned graph energy improve binary link prediction
as the inference budget grows? The experiment compares one learned energy
model at several refinement budgets with a direct Graph Transformer.

## Setup on Apple Silicon

Run from the repository root with Python 3.12 and uv. If needed, create the
local interpreter with `conda create --prefix .conda-env python=3.12`.

```bash
conda activate "$PWD/.conda-env"
export VIRTUAL_ENV="$CONDA_PREFIX"
uv sync --active --locked
uv run --active --locked ruff check .
uv run --active --locked pytest -q
```

The first data run downloads the QM9 catalog through TorchMolecule. Cached
data under `data/catalog` can be used with `HF_HUB_OFFLINE=1`.

```bash
# CPU pipeline check with 40 molecules and one epoch
uv run --active --locked graph-ebt train --smoke --accelerator cpu \
  --output artifacts/graph-ebt/cpu-smoke

# Test the fully unrolled training loop on native MPS before a long run
uv run --active --locked graph-ebt train --smoke --accelerator mps \
  --output artifacts/graph-ebt/mps-smoke
```

## Run the experiment

Edit `configs/qm9_link_prediction.yaml` for dataset size, corruption, model
capacity and refinement hyperparameters. Use the same config for both models.

```bash
caffeinate -dimsu uv run --active --locked graph-ebt train \
  --accelerator mps --output artifacts/graph-ebt/qm9

caffeinate -dimsu uv run --active --locked graph-ebt train --kind baseline \
  --accelerator mps --output artifacts/graph-ebt/baseline

uv run --active --locked graph-ebt evaluate --accelerator mps \
  --checkpoint artifacts/graph-ebt/qm9/selected.ckpt \
  --output artifacts/graph-ebt/reevaluation

uv run --active --locked graph-ebt plot --output artifacts/graph-ebt/qm9 \
  --baseline-results artifacts/graph-ebt/baseline/trajectory.csv
```

Training selects the checkpoint with lowest validation BCE, runs Lightning
test, and evaluates the selected checkpoint. Evaluation uses the configuration
saved in the checkpoint. Each output folder contains the resolved YAML,
hardware metadata, split sizes, step-level CSV and plots. Training adds
Lightning's CSV logs, loss curves and checkpoints. Use a fresh output directory
for each seed or setting. On Linux, select an appropriate locked Torch build
with `uv sync --locked --extra cpu` or `--extra cuda`.

For each of three test molecules, `molecule_N.png` is a compact overview,
and `molecule_N_all_steps.png` shows the target, context and every refinement
step from 0 to the largest inference budget.

## What is measured

- **Task.** Remove existing edges symmetrically. Keep atom identities fixed.
  Drop hydrogens, bond types, coordinates and property labels. The padded
  tensors admit only C, N, O and F. Molecules lacking an edge or a true
  non-edge are excluded. Split molecules before corruption. Training corruption
  is dynamic. Validation and test corruption are fixed per example.
- **Model.** The energy is a learned compatibility scalar. The edge-aware
  encoder receives observed bonds and a continuous candidate separately, uses
  permutation-invariant pooling, and omits positional embeddings. GraphDiT's
  installed transformer provides a diffusion-oriented interface. This project
  uses a short dense attention implementation with ordinary matmul and
  softmax so the differentiated attention path can be tested explicitly.
- **Optimization.** Draw one Gaussian logit per unordered pair, decode through
  sigmoid, and clamp observed edges, padding and diagonals. Unroll gradient
  descent on the logits with `create_graph=True` during training. AdamW updates
  the energy model from final masked BCE. Validation, test and inference use
  `inference_mode=False` in Lightning and enable gradients locally for logits.
  The baseline uses the same encoder architecture and a symmetric edge head.
- **Metrics.** BCE, ROC-AUC, average precision, precision, recall and F1 are
  computed over pooled unobserved upper-triangle pairs. ROC-AUC is blank if
  the pooled targets contain a single class. Hits@5 counts whether any of the
  five highest-scoring valid pairs is positive, averaged over graphs with a
  hidden edge. Energy decrease is measured against the previous iteration.
  One rollout per batch provides shared initialization across budgets, with
  requested budgets flagged in the CSV. Timing is synchronized and indicative,
  collected during diagnostics without a separate warmed benchmark.

The prototype follows the original EBT principle of optimizing candidate
predictions through a learned scalar energy. Its graph-specific adaptations
are undirected logits, observed-edge constraints, and masked binary
reconstruction BCE through a fully unrolled trajectory. The initial setting
uses fixed step size and an unweighted outer objective. Energy decrease and
link accuracy are distinct measurements. The original paper also studies
replay, noise during optimization, and randomized inner-loop settings.
Those are outside this first experiment.

## Initial smoke result

The one-epoch MPS check used 40 QM9 molecules split into 32 train, 4 validation
and 4 test. Between steps 0 and 32, mean learned energy moved from -6.4834 to
-6.4863, while BCE moved from 0.7966 to 0.8179 and average precision from
0.0795 to 0.0776. This is a pipeline check on four held-out molecules. The
10,000-molecule run is needed for an experimental comparison.

## E1 diagnostics

Training uses unweighted BCE on the final refinement step.
`class_counts.json` reports eligible positive and negative pairs by split.
`trajectory.csv` records per-step ranking, unweighted BCE, recovered edges,
false positives and class-specific probabilities and gradients.
Metrics use probability threshold 0.5 by default. The additional validation
threshold is fitted at the training budget and frozen across test steps.
Oracle top-K recall uses the true number of hidden edges as a diagnostic.

References: [EBT paper](https://arxiv.org/abs/2507.02092),
[official implementation](https://github.com/alexiglad/EBT),
[TorchMolecule](https://github.com/liugangcode/torch-molecule).

## Joint structural Graph-EBT

The optional joint encoder updates node, edge and global representations.
See the [architecture and pilot guide](docs/joint_structural.md) for controlled
variants, validation selection and Apple MPS commands. The
[unified analysis notebook](notebooks/graph_ebt_analysis.ipynb) reads the recorded metrics,
profiles and molecule examples.

For the controlled comparison with the literature reference, use the
[JS-Core and JS-Extended guide](docs/joint_core.md) and the reference comparison section in the unified analysis.

For typed binary and categorical molecular completion, see the
[milestone guide](docs/molecular_completion.md) and the molecular sections of the unified analysis.

## Gradient matching for binary Graph-EBT

The optional [gradient-matching package](src/graph_ebt_gm/README.md)
adds TGM/RGM objectives with a matched reference encoder and inference loop.
It includes separate [training](notebooks/graph-ebt-gm-training.ipynb) and
[analysis](notebooks/graph-ebt-gm-analysis.ipynb) notebooks.
