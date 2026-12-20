# Conditioned Graph-EBT with gradient matching

The original baseline is the Python package `src/graph_energy`. This
addition is separately importable as `graph_ebt_gm`. The binary JS-Structural
model consumes the observed graph and sigmoid-decoded logits. The direct
control uses the same encoder family. The prior is already a fixed Gaussian
draw. There is no trainable prior to freeze. Candidate logits are packed
once per valid unordered pair. Existing masks preserve observed edges,
exclude padding and diagonals, and are derived from observable inputs.
The baseline code, refinement loop, preprocessing, energy sum and optimizer
remain unchanged.

The adaptation is inspired by [Graph Energy Matching](https://arxiv.org/abs/2603.23398),
[Energy Matching](https://arxiv.org/abs/2504.10612) and
[Energy-Based Transformers](https://energy-based-transformers.github.io/).
It studies supervised conditional link prediction in continuous logit
coordinates. It does not implement a generative likelihood, discrete
transport sampler, switching scheme or Metropolis-Hastings stage.

## Objective

Given binary labels y and a fixed initial draw z0, form z* = c(2y−1).
For interpolated states, draw one independent t per graph and form
zt = (1−t)z0 + tz*. TGM matches the negative energy gradient to z*−z0
and RGM matches it to z*−zt. A perfect residual field is the negative
gradient of a quadratic centered at z*. The learned potential is the
original expressive Transformer energy and has no guarantee of converging
to that target. The explicit output confidence is finite. Any initial
logit already beyond the corresponding target may move back toward it.
The evaluation identity file records the fraction outside ±c.

The gradient is taken with create_graph=True, including the sigmoid
Jacobian. The sampled state and its target direction are detached,
so matching changes the energy parameters without propagating through
the sampler. Targets never enter the energy model as hidden inputs.
GM-only modes omit the unrolled final BCE computation. At zero GM weight
the final masked BCE delegates to the original implementation. The
energy remains a sum. Normalization is applied to matching residuals
within each graph and does not change the baseline inference step size.
The class-balanced reduction averages present classes within each graph,
then averages graphs with editable pairs. Empty masks contribute no
supervised pairs. TGM on the exact target is rejected because the
constant field can drive the logit past that target.

## Files and configuration

- `losses.py`: state sampling, finite transport targets and masked reductions.
- `model.py`: Lightning subclass with final BCE and auxiliary higher-order GM.
- `training.py`: controlled presets, fit, validation selection and export.
- `evaluation.py`: paired trajectories, diagnostics, synchronized timing,
  and analytical quadratic control centered on a frozen direct predictor.
- `landscape.py`: centered 1D and 2D sections and finite-difference checks.
- `diagnostics.py`: checkpoint-only robustness sweeps and energy correlations.

The default [YAML](../../configs/graph_ebt_gm.yaml) uses the 1,000-molecule
protocol, the 64-wide two-layer JS-Structural encoder, three training steps,
FP32, and the original AdamW settings. Variants select the fixed prior,
original EBT, direct, TGM-only, RGM-only, EBT+TGM and EBT+RGM. Set
`target_logit_magnitude`, `matching_reduction`, `state_sampling`,
`lambda_ebt` and `warmup_epochs` under `gradient_matching`. The standard
protocol uses initial plus interpolated states. The on-policy option draws
a random budget from 1 to K_train and detaches the resulting state. Its
scoring cost is additional to the regular unroll. The perturbed option
adds Gaussian noise to an interpolated state. Warm-up is optional and
disabled by default.

## Commands on Apple Silicon

```bash
conda activate "$PWD/.conda-env"
export VIRTUAL_ENV="$CONDA_PREFIX"
uv sync --active --locked --group notebooks

uv run --active --locked python -m graph_ebt_gm.training \
  --accelerator mps --smoke --experiment ebt-residual --landscape \
  --output "artifacts/graph-ebt/gm-check-$(date +%Y%m%d-%H%M%S)"

OUT="artifacts/graph-ebt/gm-first-$(date +%Y%m%d-%H%M%S)"
for name in prior ebt direct transport residual ebt-transport ebt-residual; do
  uv run --active --locked python -m graph_ebt_gm.training \
    --accelerator mps --experiment "$name" --lambda-gm 0.1 \
    --landscape --output "$OUT/$name" || break
done
```

This first run puts both jointly trained variants at lambda 0.1 and c=4.
Then repeat paired validation runs at 0.01 and 1.0, using new output paths.
For multi-seed ablations use --seed 42, 43 and 44 with consistent dataset
settings. Options --seed, --samples, --epochs, --batch-size, --train-steps
and --lambda-gm override the YAML. Pass --initial-checkpoint for a
separate fine-tuning protocol with the same encoder and head. Weights
are loaded strictly and the optimizer starts fresh.

```bash
uv run --active --locked python -m graph_ebt_gm.diagnostics \
  --accelerator mps --checkpoint "$OUT/ebt-residual/checkpoint_best.pt" \
  --initialization perturbed_prior --perturb-std 0.25 --step-size 0.5 \
  --output "$OUT/ebt-residual/robustness/perturbed-half-step"

uv run --active --locked python -m graph_ebt_gm.diagnostics \
  --accelerator mps --checkpoint "$OUT/direct/checkpoint_best.pt" \
  --quadratic --output "$OUT/direct/robustness/quadratic"
```

The standard-normal prior and the Gaussian control coincide at the
baseline standard deviation of one. The perturbed prior adds independent
logit noise. Quadratic descent uses E(z)=0.5*sum((z−z_direct)^2) over
editable pairs and includes the direct forward in timed inference. At
step size 1 it reaches the direct logits in one update.

All training and exploratory checkpoint evaluation use validation AP,
with checkpoints selected at the training budget and inference budgets
selected from validation curves. To run test after freezing the budget,
use the same diagnostic command with the original checkpoint settings,
`--frozen-budget K`, and a fresh output directory. The regular inference
call does not receive targets. Ground truth enters metrics and landscape
probes afterward.

## Artifacts and notebooks

Open [training](../../notebooks/graph-ebt-gm-training.ipynb) for mask checks,
initialization statistics, gradient verification and training presets.
Choose SMOKE_TEST or FULL_EXPERIMENT in the configuration cell. Open
[analysis](../../notebooks/graph-ebt-gm-analysis.ipynb) and set
`GM_ANALYSIS_ROOT` to the artifact parent. Use Run All to compare the
recorded runs. Neither notebook uses the prior molecular categorical
experiments as a comparison cohort.

Each trainable run saves config, CSV logs, best and last Lightning
checkpoints, validation trajectories, paired input hashes and timings.
The fixed prior has no checkpoint or training metrics. Matching has
a second-gradient memory cost. Timing samples synchronize MPS/CUDA,
and inference timing excludes diagnostic gradient captures. MPS
allocations are sampled tensor allocations, not true peaks. CUDA peak
is recorded where available and CUDA execution was not exercised here.
Mixed precision is rejected for this prototype. The reported aggregate
training parameter-gradient norm is taken before optimizer clipping.

The one-dimensional diagnostic computes the chain-rule derivative and
a central finite difference, including points beyond the target.
The 2D diagnostic fixes a seeded valid orthogonal direction with the
same norm as the target direction, centers at the initial energy, and
projects the rollout. Lower energy in a plotted section does not imply
improved AP or a global optimization guarantee. Energy–quality
correlations are calculated per graph before aggregation. One-class
and constant sequences are omitted where a statistic is undefined.

## Verification on the development machine

The full native suite passed 60 tests, including the MPS double-backward
test. A CPU experiment suite exercised all seven presets with 40 QM9
molecules, one training epoch and four validation graphs. A native MPS
Lightning smoke completed for joint RGM. The synthetic training check
reduced residual matching loss from 10.5791 to 0.1140. That check measures
fit on a fixed synthetic example. Both notebooks' code cells ran
successfully, and the analysis notebook rendered 16 figures from the
verified CPU artifact root.

The CPU smoke runs have the same paired input SHA-256. The quadratic
control at step size 1 reproduced the direct predictor's AP and BCE
after one step, up to rounding. The perturbed-prior validation diagnostic
reached 128 steps with zero nonfinite editable logits on this tiny set.
The 1D check for joint RGM had a mean absolute difference of 0.018
between autograd and central differences, with maximum 0.375; ReLU and
extreme-value pooling can introduce kinks. The finite-difference overlay
keeps those discrepancies visible.

On four validation graphs, the Gaussian prior and all learned energy
smoke runs selected K=0 with AP 0.2772. This only establishes execution.
The 1,000-molecule multi-seed matrix, weight and sampler ablations, and
any held-out test comparison remain pending. Measured local artifact roots:
`artifacts/graph-ebt/gm-verified.3S4NwPCW` for CPU and
`artifacts/graph-ebt/gm-native.Mma3SuGW` for the MPS smoke.
