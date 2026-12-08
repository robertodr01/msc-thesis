# Joint Structural Graph Energy Transformer

This document records the first, customized JS-Full prototype and its
original measurements. It is the `joint_structural` configuration.
The [JS-Core and JS-Extended comparison](joint_core.md) uses a separate
reference-faithful Transformer and independent extension switches.

This implementation starts from remote E1 commit
`07ccbfe22d0a09fe9f6a2971c0f8253beab75016`. E1 uses dot-product attention
with an additive bias from the context and candidate edges. When all node
features are equal, its normalized attention averages identical value vectors.
Its node stream therefore cannot distinguish the tested homogeneous path and
star, although its pair-energy head can still read individual edge features.
An omitted `model.encoder` loads the E1 module with the original parameter names.

## Structural information and joint updates

JS-GraphEBT borrows feature-wise edge FiLM and joint node-edge-global updates
from [DiGress (Vignac et al., ICLR 2023)](https://arxiv.org/abs/2209.14734).
We inspected the reference
[Transformer](https://github.com/cvignac/DiGress/blob/main/src/models/transformer_model.py)
and [structural feature code](https://github.com/cvignac/DiGress/blob/main/src/diffusion/extra_features.py).
This implementation uses continuous candidate features, observable context
conditioning, edge-aware value messages and a scalar learned energy. The
training objective is the original EBT final-step BCE.

For masked symmetric adjacency M, degrees are row sums, pair common-neighbor
features are the off-diagonal entries of M², and triangle weights per node
are diag(M³)/2. Summing rows gives twice the graph edge count, while summing
triangle weights gives three times the graph triangle count. These statistics
are computed for observed C and sigmoid-decoded candidate A. Candidate
statistics are recomputed at every refinement step with the gradient intact.
The feature extractor masks diagonals and padding before matrix products.

The encoder embeds node, edge and global inputs separately using SiLU MLPs.
Each joint block modulates per-feature query–key products with the current
edge state. Feature-wise softmax across destination nodes weights node values
and projected edge messages. The latent edge stream is updated from the
modulated interactions and explicitly symmetrized. A separate global stream
uses means and population variances of valid nodes and unordered pairs.
Its state can condition node and edge updates through separate FiLM projections.

The energy head sums pair contributions over valid unordered pairs. Its inputs
are symmetric endpoint sum/product, final latent edge features, and the original
two adjacency channels. An optional head contributes a scalar global energy.
The direct control uses context as its candidate and decodes symmetric edge
logits in a single pass through the same encoder. The last global state has no
separate direct readout.

Transformer layers update the latent representations. Each EBT refinement
step runs the complete energy network again and updates only the packed logits
via the gradient of summed energy. The outer optimizer differentiates through
all training refinement steps and updates the energy parameters once per batch.
This requires explicit math attention and higher-order derivatives.

A joint forward uses dense pair states and feature-wise attention intermediates
of order B×N²×hidden width, plus B×N³ matrix-product work for adjacency powers.
Training retains intermediate tensors for the unroll, so increasing its length
raises memory use. The encoder supports configurable node width, observable
edge channels and padded sizes. The QM9 adapter supplies four heavy-atom
features. Experiments cover dense undirected binary link prediction with
fixed node identities.

## Controlled configurations

Use `--variant` for the pilot presets, or `model.encoder: joint_structural`
in YAML for the full encoder and configurable component flags.

| Preset | Change |
| --- | --- |
| `e1` | Remote E1 architecture |
| `edge-values` | E1 plus an edge value projection with raw context and candidate channels |
| `js-static` | Structural node/pair inputs, a learned edge embedding, scalar attention and edge-aware values |
| `js-dynamic` | Adds per-layer latent edge updates |
| `js-film` | Adds feature-wise multiplicative edge modulation |
| `js-global` | Adds global structural features, global updates and conditioning |
| `js-full` | Adds the global energy readout |

The first joint preset introduces both structural inputs and learned pair
embeddings. Subsequent presets keep the same node and edge widths. The global
preset introduces both global state and its conditioning, so that comparison
measures their combined contribution.

## Reproduce the pilot

From the repository root with the Python 3.12 environment active:

```bash
export VIRTUAL_ENV="$CONDA_PREFIX"
uv sync --active --locked
uv run --active --locked pytest -q
caffeinate -dimsu bash scripts/run_joint_pilot.sh \
  "artifacts/graph-ebt/js-pilot-$(date +%Y%m%d-%H%M%S)" mps
```

The runner uses 1,000 molecules, seed 42, 20 epochs, batch size 32, FP32
and the E1 step size of 1.0 at three training updates. It picks checkpoints
by validation AP at the training horizon, then freezes a deployment budget
using the best validation AP over the configured budgets. The F1 threshold
is calibrated once at the training horizon. Test CSVs record every step
through 32. The direct baseline has one forward, reported at step zero.
The original architecture remains reproducible. Training via this CLI now
uses the shared AP checkpoint selection, including E1 in the controlled pilot.

The fit profiler uses synchronized epoch and validation boundaries and
samples three optimization batches per epoch after the first batch. Inference
profiling warms up once per budget and times up to four batches with diagnostic
energy calls, plots and serialization outside the timed interval. Sampled MPS
tensor allocation is current allocation at selected boundaries. It can miss
transient allocation peaks and does not measure all driver memory.

The energy diagnostic CSV stores candidate energy and missing-edge prediction
error by graph, candidate and relaxed magnitude. Incorrect candidates maximize
wrong placements at matched density given the available negatives. Partially
correct candidates retain roughly half the true missing edges when possible.
The excessive candidate adds up to the number of true missing edges in
false edges. Initial and final candidates are recorded at their actual logits
and in the matched-scale binary controls. Target-derived states are evaluated
after the test rollout.

## Pilot results on Apple MPS

The recorded run is `artifacts/graph-ebt/js-pilot-20261207-130816`.
The [analysis notebook](../notebooks/graph_ebt_analysis.ipynb) reads its
checkpoints' evaluation artifacts. The pilot has one seed and 100 test graphs.

| Model | Parameters | Frozen inference budget | Validation AP | Test AP | Test BCE | Fit (s) | Inference (ms/graph) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 75,728 | 32 | 0.0961 | 0.0966 | 0.4440 | 14.95 | 2.522 |
| E1 + edge values | 75,984 | 32 | 0.1845 | 0.1932 | 0.2806 | 40.13 | 3.316 |
| JS-Full | 169,570 | 3 | 0.1720 | 0.2005 | 0.2304 | 51.95 | 1.065 |
| Joint direct | 168,481 | 1 forward | 0.1742 | 0.2006 | 0.2278 | 10.31 | 0.139 |

At a fixed three-update test budget, E1, E1 with edge values and JS-Full
reached AP 0.0972, 0.1972 and 0.2005, respectively. The edge-values variant
led validation AP. JS-Full reached similar test AP to the joint direct
predictor, with about 7.7 times its inference latency at the frozen budget.
JS-Full fit took roughly five times as long as joint direct. Sampled MPS
allocations were 1.19, 1.20, 2.64 and 2.38 MiB for E1, edge values, JS-Full
and joint direct, respectively. These samples do not measure peak memory.

At logit magnitude 4, JS-Full ranked the correct target below the
matched-density incorrect candidate on 80% of test graphs, versus 70% for
E1 with edge values and 54% for E1. JS-Full ranked the target below the
observed context on 2%, equal to E1 and above the 0% of the edge-values
variant. Thus the pilot shows better discrimination at matched density,
while the preference for an incomplete context persists. From three to
32 test updates, JS-Full mean energy fell by a further 1.23 units while AP
fell from 0.2005 to 0.1991. At threshold 0.5, 99% of JS-Full predictions at
step three matched the context. The results support an encoder effect
in this pilot and leave an advantage for iterative inference unestablished.

The native suite passed 19 tests. The fixed synthetic overfit reduced
BCE from 0.734162 to 0.012226. The CPU and native MPS Lightning smoke
runs each completed four optimizer updates. Smoke fit times were 0.12 s
and 3.98 s, respectively, including startup; these serve as execution
checks. The complete architecture sweep and 10,000-molecule experiments
were left pending. If a pilot run is interrupted, rerun the same command
with the same directory and append `--resume` after the accelerator.
