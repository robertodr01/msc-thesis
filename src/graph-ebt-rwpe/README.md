# Graph-EBT with random-walk positional encoding

This experiment asks whether explicitly encoding graph structure improves energy-guided link prediction on QM9, and whether the derivative through that structure improves edge updates. The sole architectural reference is `07ccbfe22d0a09fe9f6a2971c0f8253beab75016` (*build first draft of ebt for graphs for linking prediction problem on QM9*).

## Model and controls

For each nonnegative, weighted adjacency, remove self-loops and edges incident to padded nodes. Divide each row by `max(weighted_degree, eps)`, with default `eps=1e-8` and a floor at the dtype's smallest normal value. Zero-degree rows remain all zero, so isolated and padded nodes have zero return probabilities at every power. The encoding stacks the diagonal of each transition-matrix power from 1 to K. In particular, the first channel is zero because self-loops are excluded. The zero encoding may still pass through learned projection biases on valid nodes.

The encoder adds a two-layer SiLU projection of each RWPE to the atom embedding, then applies the reference node mask. The reference attention blocks receive the same two edge channels, observed and candidate. The same nonlinear pairwise head sums energy over valid unordered pairs. Gaussian initialization, fixed observed bonds, sigmoid probabilities on packed unknown edges, gradient descent on temporary logits, training unroll, inference detachment and unweighted outer BCE retain the reference formulation.

| CLI variant | YAML settings | Additional node input | Trainable parameters at K=8, H=64 |
|---|---|---|---:|
| `none` | `rwpe.mode: none` | Original atom embedding | 75,728 |
| `context` | `rwpe.mode: context` | Observed graph returns | 80,464 |
| `candidate` | `rwpe.mode: candidate, detach: false` | Current soft graph returns with full derivative | 80,464 |
| `detached` | `rwpe.mode: candidate, detach: true` | Current soft graph returns with stopped input derivative | 80,464 |
| `hybrid` | `rwpe.mode: hybrid, detach: false` | Separate observed and current soft graph projections | 85,200 |
| `matched` | `rwpe.mode: matched` | Added MLP on the four atom channels | 80,484 |
| `direct` | `--variants direct` | Reference feed-forward Transformer | 75,601 |

The atom-only control uses width 68 at the primary setting, adding 4,756 parameters versus 4,736 for a single RWPE projection. Hybrid is a secondary comparison with two projections. The baseline-equivalence test loads the original implementation directly from Git and compares shared state, energy, logits and gradient at each captured step. The disabled encoder instantiates no additional parameters.

The dynamic and detached models produce identical forward energies given identical weights and inputs. Detachment occurs before the trainable projection. Consequently, the detached model follows a **surrogate refinement gradient**. Its numerical energy still depends on the candidate's return probabilities and can increase along that surrogate trajectory.

## Experimental protocol

The default YAML retains the reference heavy-atom QM9 filters, deduplicated and sorted SMILES, molecule-level seeded split, bond deletion, model width and depth, optimizer and training schedule. The evaluation adds step 3 to the original budget list and captures every intermediate step. Separate seeded streams match shared weights, epoch-specific training corruptions, sample order and Gaussian draws across variants within each seed. Validation and test corruption and initialization retain the reference seed offsets. Model selection uses minimum validation BCE. The validation F1 threshold at the training budget stays fixed for every test budget. Standard precision, recall and F1 use the reference zero-logit threshold, and the CSV also lists calibrated values and predicted probabilities for true and false positives at the validation threshold.

Only observed adjacency, valid nodes, original atom features and current candidate adjacency enter the model. The observed graph stays fixed. The target supplies outer BCE labels and evaluation labels, and is used to construct post-hoc diagnostic probes. Inference also accepts inputs without a target. All edge metrics and gradient sign statistics use only valid unknown upper-triangular pairs.

## Running from the repository root

Use Python 3.12 and the checked-in lockfile. On Linux, add the appropriate `--extra cpu` or `--extra cuda` to the uv invocation. The first run may download QM9 via TorchMolecule into `data/catalog`. With a populated cache, set `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` for offline runs.

```bash
uv sync --locked
uv run --locked ruff check src/graph-ebt-rwpe
OMP_NUM_THREADS=1 uv run --locked pytest -q

# Smoke experiment on 40 molecules, with one epoch and a smaller encoder
OMP_NUM_THREADS=1 uv run --locked graph-ebt-rwpe train --smoke --accelerator cpu \
  --variants none context candidate detached hybrid matched direct --output artifacts/rwpe-smoke

# Primary experiment at K=8
uv run --locked graph-ebt-rwpe train \
  --variants none context candidate detached hybrid matched --seeds 42 43 44 \
  --output artifacts/rwpe-full

# Ablation, including cached K=8 runs if the primary experiment is already complete
uv run --locked graph-ebt-rwpe train --variants context candidate \
  --walk-lengths 2 4 8 16 --seeds 42 43 44 --output artifacts/rwpe-full

# Re-evaluate one selected checkpoint
uv run --locked graph-ebt-rwpe evaluate \
  --checkpoint path/to/selected.ckpt --output artifacts/rwpe-eval

# Regenerate plots from explicitly selected, comparable run directories
uv run --locked graph-ebt-rwpe plot \
  --runs path/to/run-a path/to/run-b --output artifacts/rwpe-comparison

# Interactive notebook
uv run --locked --group notebooks jupyter lab src/graph-ebt-rwpe/notebooks/graph_ebt_rwpe_analysis.ipynb
```

In the notebook select a smoke or full profile, variants, seeds, and backend. For existing checkpoints, supply a selected checkpoint or completed run directory in `CHECKPOINTS`. Train and evaluation runs are cached by configuration, backend metadata and implementation digest. Give each plot command one intended cohort. The paired comparisons assume that matching seeds identify matching splits. The notebook keeps primary and ablation figures in separate directories. Source notebook cells contain no precomputed outcomes.

## Diagnostics and artifacts

- `selected.ckpt`, `config.yaml`, `hardware.json`, `dataset.json`, `run.json` and Lightning CSV logs record the run and its checkpoint selection. `trajectory.csv` records metrics and cost at each requested budget, plus intermediate diagnostics. `graphs.csv` preserves graph-level statistics, and `diagnostics.npz` holds the packed masks, labels, logits, energy, gradient vectors and node return probabilities.
- For a true missing edge the favorable gradient is negative, and for a non-edge it is positive. The absolute near-zero threshold is `1e-8`. Rates and magnitude summaries are computed separately by class. Raw signed values are retained for plotting and reanalysis.
- Decomposition uses the same checkpoint in evaluation mode at the same candidate logits. It computes the total and candidate-RWPE-stopped derivatives, then subtracts the latter from the former. `decomposition.csv` records contribution norms, ratio, cosine, sign agreement, class-specific gradient statistics and correction/worsening rates. Rates use all unknown pairs per graph as their denominator. Undefined ratios and cosines are blank. For a detached checkpoint, the total is a post-hoc derivative of the numerical energy, whereas the direct term is the actual refinement gradient.
- `landscape.csv` contains energy, AP and BCE for anchors, interpolation and single unknown-pair edits. Unknown target-aligned logits are +4 for true edges and -4 for true non-edges. The relaxed observed-context anchor uses -4 on all unknown pairs. Each intervention changes one eligible pair between -4 and +4 with others fixed at initialization. All these candidates go through the same candidate parameterization. Energy comparisons are meaningful within a checkpoint. Numerical scales can differ across checkpoints. Pearson correlations use per-graph AP/BCE and are undefined for constant series.
- RWPE analyses compare observed, initial candidate, later candidate and clean-target encodings. Within-graph variance averages the per-walk node variance. Between-graph variance uses per-walk graph means. Encodings at the trained K are saved for every intermediate budget. RMSE compares valid nodes and channels, without reordering atom identities.
- `examples.json` stores matched examples, soft candidates and validation-threshold reconstructions. The PDF and PNG figures cover learning curves, refinement, gradient decomposition, energy probes, RWPE, ablation, runtime, memory, parameters and qualitative reconstruction. Cohort tables preserve individual scores, across-seed sample SD and paired deltas against step 3 or the original EBT. Undefined statistics remain blank.

## Scope and limitations

The architectural addition is the node embedding branch. Context RWPE is recomputed from the same observed graph each time, so there is no stateful encoding cache. Engineering deviations from the reference are independent seeded training streams, checkpoint/metric artifacts, stand-alone comparison tooling, the extra evaluation budget, and a lightweight clone of the reference code. The optional smoke profile reduces dataset size, encoder width/depth and epochs for integration testing.

Dense RWPE takes `O(B K N^3)` time per evaluation and up to `O(B K N^2)` saved intermediates for differentiation. Unrolled training retains the derivative graph across training steps. Gaussian initialization creates a dense weighted graph that can suppress node-to-node differences, and return probabilities can coincide for structurally symmetric nodes. The finite target-aligned probes approximate binary clean/observed graphs. Neither monotone energy nor a favorable gradient alone establishes better ranking.

Training time is synchronized wall time for the fit, including validation. Inference timing uses independent budget runs and excludes data loading, transfer, initialization and diagnostics. CUDA peak memory is peak allocated tensor memory. The reference DeviceManager does not expose a peak on MPS or CPU. CPU smoke results cannot establish accelerator behavior, cross-device reproducibility or statistical gains.

## Typed bond completion and energy alignment

Use `--typed` to predict no bond, single, double, triple, or aromatic for each unknown unordered pair. The node inputs are fixed C/N/O/F identities. Observed bonds provide their types and stay fixed during refinement. This representation uses heavy atoms and bond types. Formal charge, stereochemistry, explicit hydrogen counts, and 3D geometry are outside the prediction target.

The candidate carries five logits per pair and the outer objective is masked categorical cross-entropy. The encoder sees observed bond types and current candidate type probabilities. RWPE uses their connectivity, with candidate edge weights given by the sum of the four bond probabilities. The full-gradient and detached variants use the same numerical energy for identical weights and inputs.

The typed profile trains with three updates and evaluates budgets 0 to 3. It selects the checkpoint by validation cross-entropy. It chooses the bond-presence cutoff to maximize typed exact match on validation at step 3 and freezes that cutoff across test budgets. Among the four bond types, the highest-scoring type is used when the presence score reaches the cutoff. The binary archives reuse their original validation F1 cutoff.

- `completion.csv` reports per-molecule MRR and Hits@1 for the first missing bond, plus mean missing bonds, false additions, wrong types, and exact match with and without types. The ranking averages include molecules with a missing bond. Ties follow the stored unordered pair order.
- `completion_graphs.csv` records energy, task loss, error counts, and step-to-step changes for each molecule. For a step with lower energy, the aggregate counts how often errors fall, hold, or rise. Each conditional fraction uses only the molecules with strictly lower numerical energy. A missing fraction denotes an empty denominator.
- A positive dot product between the update gradient and the task gradient predicts a lower task loss to first order. The report compares this prediction with the observed change and tracks the alignment of the direct and RWPE gradient components on the same candidate. For numerical energy, the predicted change is the negative step size times the dot product between the numerical energy gradient and the gradient used in refinement. These two gradients can differ with detached RWPE. Spearman correlations measure agreement in observed energy and error changes within each run and step.
- `energy_anchors.csv` gives a target-aligned probe and a relaxed observed-context probe for each typed test molecule. The designated class uses logit +4 and the remaining classes use -4 on the unknown pairs. Both probes preserve the observed bonds. They are computed after inference.

```bash
# Compare typed EBTs at the same three-step budget
uv run --locked graph-ebt-rwpe train --typed --accelerator mps \
  --variants none context candidate detached --seeds 42 43 44 \
  --output artifacts/rwpe-typed-full

# Recompute the same diagnostics from completed binary runs without training
uv run --locked graph-ebt-rwpe analyze-completion \
  --runs artifacts/rwpe-full/*/ --max-step 3 \
  --output artifacts/rwpe-binary-completion
```

The offline command accepts completed run directories with `run.json` and `diagnostics.npz`. Omit `--max-step` to include the longer trajectories already recorded for the binary experiment.

### Diagnose the decoder and train with an energy ranking loss

The offline analysis adds `oracle_diagnosis.csv` to each run. It compares the
frozen validation threshold with selecting the top *k* pairs by bond presence.
In the oracle row, *k* is the true number of hidden bonds. Rows report bond recall,
connectivity exact match, typed exact match and errors by number of hidden bonds.
The oracle is a diagnostic that uses the labels. Deployment still uses the cutoff
selected on validation.

Typed evaluation also saves `energy_ranking.csv` and `energy_ranking_graphs.csv`.
The connectivity probe exchanges the stronger and weaker candidate distributions
between a missing true edge and a true non-edge. Both proposals have the same
distribution of confidence and the same total bond probability. The type probe
swaps the true class and its strongest competing bond type at one missing edge,
keeping its probability of bond presence fixed. These edits preserve observed
bonds. A positive energy gap means the more target-aligned proposal has lower
energy. The reported accuracy counts strict orderings, with ties counted as
failures. The type probe assesses class preferences given a missing-edge location.

Ranking training adds `weight * relu(margin - (E(worse) - E(better)))`, averaged
over valid probe pairs, to the step-3 cross-entropy. The probes come from detached
final candidates. Their loss trains the energy network directly, while the
cross-entropy still differentiates through all three updates. The checkpoint
criterion is validation cross-entropy. Weight zero is the matched baseline.

```bash
# Validation pilot. Three runs on seed 42, each with the normal epoch budget.
caffeinate -i uv run --locked graph-ebt-rwpe train --typed --accelerator mps \
  --variants candidate --seeds 42 --ranking-weights 0 0.01 0.05 \
  --ranking-margin 1 --validation-only --progress-bar \
  --output artifacts/rwpe-ranking-pilot

# Confirmation. Replace the example weight with the one chosen on validation.
caffeinate -i uv run --locked graph-ebt-rwpe train --typed --accelerator mps \
  --variants candidate --seeds 42 43 44 --ranking-weights 0 0.01 \
  --ranking-margin 1 --progress-bar --output artifacts/rwpe-ranking-confirm

# Oracle count diagnostics from archived test predictions
uv run --locked graph-ebt-rwpe analyze-completion \
  --runs artifacts/rwpe-typed-full/*-k8-s*/ --max-step 3 \
  --output artifacts/rwpe-typed-diagnosis
```

Pilot evaluation reads validation predictions only. Compare `task_loss`,
`connectivity_energy_order`, and `bond_type_energy_order` at step 3 in
`ranking_runs.csv` before choosing a positive weight for confirmation.
The run folder contains the full trajectories and ranking probes. The sweep
folder contains `ranking_comparison.pdf` and the individual and aggregated CSVs.

### Warm-start validation experiment

Train a direct typed predictor with context RWPE and compare its output with
three steps of a frozen typed EBT from either the direct logits or Gaussian
initialization. All three are decoded with the presence cutoff chosen for the
direct predictor on validation. The validation split is also used for checkpoint
and cutoff selection, so this first comparison is exploratory.

The direct predictor supplies eight proposals per molecule. The pool includes
the threshold decode, the joint MAP decode and six independent categorical
draws. Both selectors receive the same pool. The probability selector uses
the sum of per-pair log-probabilities with the presence logit shifted by the
validation cutoff. The energy selector uses logits of +4 for the chosen class
and -4 for the others. The target is used to measure the oracle coverage and
the excess errors of each selector.

```bash
caffeinate -i uv run --locked python -m graph_ebt_rwpe.warm_start \
  --ebt artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt \
  --accelerator mps --output artifacts/rwpe-warm-start-s42
```

The command saves the per-molecule comparison in `graphs.csv` and the aggregate
counts in `summary.json`. To score test with the same proposer after model
selection, add `--split test`, point `--direct` at the best checkpoint from
the validation run, pass its cutoff to `--cutoff`, and choose a separate output directory.
