# Thinking longer on the frozen edge-aware EBT

## Prespecified protocol

Reference is E2 seed 42, epoch 50, global alpha, from commit 09e599b's
archived study. The comparison checkpoint is B2, which has been verified
to reproduce E0 at epoch 10 and uses the same legacy architecture and
training recipe. The saved 500/500 split is checked against reconstructed
molecular fingerprints. No test-set metrics are computed or used.

The frozen grid has budgets 0, 1, 2, 3, 4, 8, 16, 32, 64.
D0 is the deterministic trained dynamics. D1 disables RMSNorm, D2 fixes
alpha, D3 disables both. Additional branches use nominal alpha .25,
.5 or 2 and noise std 1, either initially or every update.
Initialization and perturbation use independent seeded streams.
The primary selection minimizes typed errors on calibration. The
secondary selection maximizes recall with at most .05 false bonds per
calibration molecule, then prefers fewer steps. A Grid cell is never
selected for its evaluation score. All cells remain exported for diagnosis.
These interventions do not establish how a model trained with a
different recurrence would perform.

The separate pool experiment uses candidate counts 1/2/4/8/16. Its
matched-inner-update diagonal is (steps, candidates) = (1,16), (2,8),
(4,4), (8,2), (16,1). This matches gradient calls, not elapsed time
or final energy evaluations. Proposals within each pool are the same
for energy, confidence, random and oracle selection. Cutoffs come from
the corresponding calibration step. For each proposal the oracle uses
target labels only after refinement.

## Alignment with the official code

The public [thinking scalability section](https://arxiv.org/html/2507.02092v1#S4.SS1.SSS2)
distinguishes additional refinement and selection among independent
proposals. At the pinned revision
19420cbeae655bbf11930219a675ade6897019e8 the shipped [NLP inference
launcher](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/inference/ebt.sh#L60-L70)
explicitly enables advanced inference, noise std 1, and two updates.
This launcher uses a placeholder checkpoint. It does not establish
the exact runtime options of every experiment reported in the paper.

- The advanced path can override alpha with a fractional multiplier
  below one or an absolute value at least one. Zero for the noise
  override means use the checkpoint noise, not disable it.
  [Override code](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L330-L345)
- Advanced refinement retains the checkpoint's softmax, energy scaling
  and RMSNorm settings. Energy scaling uses one detached energy per token.
  Graph-E2 applies one clipped factor per graph from energy divided by
  valid pair count. This remains a substantive difference.
  [Update code](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L452-L512)
- The optional lower-energy acceptance gate compares proposals before
  RMSNorm, per token. The shipped launcher does not enable it. The
  molecular sweep does not add a gate, since accepting by token
  cannot be transferred directly to a globally scored molecular proposal.
- The official first-step guard checks the landscape index. For S2's
  single time-embedded landscape, repeated updates reuse index zero.
  The graph initial-only diagnostic instead perturbs only the first
  actual update. The every-update variant follows the shipped noise
  policy. Final scoring uses the unperturbed graph state.
  [Landscape loop](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L535-L565)
- NLP self-verification selects per token. QM9 uses full proposals and
  one global energy. The graph backbone holds one shared landscape and
  has no learned time prefix. The training range 2–4 is kept for the
  confirmation study; T1/T2 are separate 2–8 and 2–16 ablations.

## Seed 42 paired results

The evaluated sample has 500 molecules and .05 nominal FP thresholds
from calibration. E2-E0 has observed FP difference 0.000 (95% interval
[-.030, .028]), recall difference +3.37 percentage points
[+1.86, +4.89], and typed error difference -.070 [-.106, -.038].
For E2 vs no bond, the min-errors saldo is -.024 [-.054, +.004].
The latter interval includes zero. These paired percentile intervals
resample molecules 5,000 times with operating points frozen and do not
measure training-seed variability.

CPU fixed-dynamics audit: from step 2 to 31, E2 gradient norm rises from
9.40 to 9.79 while effective logit displacement drops from 1.44 to .40
and probability displacement from .108 to .019. Effective CE alignment
goes from .055 to -.0013. At step 31, energy decreases on 19.8% of
molecules and only 1.0% of those have fewer typed errors under the
historical cutoff. At step 2, the corresponding conditional improvement
is 16.3%. This distinguishes energetic decrease from reconstruction
quality. The mean positive-negative presence separation changes from
2.068 at step 2 to 2.111 at step 31. The native trajectories are
consistent with a useful early transformation and diminishing later
improvements, rather than vanishing ambient gradients.

## Prespecified multi-seed confirmation

Use seed 42 only as exploratory reference. Independently train E0 and E2
from scratch through epoch 50 for seeds 43 and 44, using the same fixed
LR, B2 objective, Gaussian candidate initialization and S2 settings.
Reuse a seed-matched E0/B2 checkpoint only if configuration, data, epoch,
optimizer budget, LR and scheduler pass verification. Each seed uses
its own deterministic QM9 split and 500/500 validation split stratified
by atom count and missing-bond count. Different seeds may contain
overlapping molecules; they are not independent datasets.

Primary endpoint is calibrated min-errors typed saldo against no bond.
Report E2-E0 and E2-no-bond paired 95% intervals per seed. Report the
six nominal FP operating points alongside the realized FP, recall and
correctly typed recoveries. Exact match and diversity are secondary.
Report a separate descriptive mean and sample SD for seeds 43 and 44;
include seed 42 separately and in a labeled all-seed summary. Do not
pool the per-seed molecule bootstrap as a confidence interval over
training seeds. Keep E3 out of the main confirmation. Do not change
this protocol after inspecting new evaluation results.

## Measured noise and matched inference budgets

A CPU rerun pairs E2's Gaussian draws explicitly across all noise
policies. At budget 64, AP is .3038 for deterministic refinement,
.3039 for noise on the first update, and .3020 for noise on every
update. The calibration-selected every-update point at step 8 reaches
1.920 typed errors (realized FP .108). Under nominal .05 FP it selects
step 3, with 1.934 errors and .082 realized FP. These are exploratory
operating points on the same validation split. The early MPS sweep
shared a generator for proposals and perturbations, so its stochastic
rows are excluded from paired conclusions. The reproducible driver now
uses separate streams for all runs. The shipped NLP launcher also leaves
the alpha override at its default and pool size at one, even though
advanced inference exposes larger pools.

For E2 at the same 16 inner updates per molecule:

| Steps × proposals | Mean proposal errors | Minimum energy | Oracle | Distinct decoded graphs |
|---|---:|---:|---:|---:|
| 1 × 16 | 1.944 | 1.934 | 1.852 | 1.272 |
| 2 × 8 | 1.934 | 1.934 | 1.920 | 1.034 |
| 4 × 4 | 1.933 | 1.934 | 1.932 | 1.002 |
| 8 × 2 | 1.940 | 1.940 | 1.940 | 1.000 |
| 16 × 1 | 1.942 | 1.942 | 1.942 | 1.000 |

Short independent trajectories are a better source of oracle candidates
than a single long trajectory. The energy selector fails to exploit most
of their advantage. More proposals add final scoring overhead beyond the
counted inner updates.

## Deterministic MPS sweep and decision

For E2 on 500 evaluation molecules, the verified deterministic AP
values at steps 2 and 64 are:

| Intervention | AP at 2 | AP at 64 |
|---|---:|---:|
| D0, original | .3021 | .3038 |
| D1, no RMSNorm | .2525 | .1641 |
| D2, constant alpha | .2918 | .2832 |
| D3, neither | .2975 | .3048 |
| Nominal alpha .25 | .3033 | .3040 |
| Nominal alpha .5 | .3024 | .3040 |
| Nominal alpha 2 | .3018 | .3040 |

Disabling only RMSNorm worsens long trajectories at the trained scale.
Disabling both avoids much of that damage, but does not produce a large
long-refinement gain. At the .05 nominal FP budget, calibration selects
D3 at step 4, with 1.920 errors, 5.92% recall and .068 actual FP on
evaluation. This point merits checking but does not show improvement
through a long trajectory. Removing normalization only in inference is
a compound perturbation of a recurrence trained with normalization.

T0/T1/T2 pilots are prepared at 500 optimizer updates each, with
unchanged truncation and 2–4, 2–8, and 2–16 sampled updates. The script
reports total inner updates, higher-order calls, wall time and actual
replay hits. These pilots and seeds 43/44 have not been trained. The
longest arms spend more compute per optimizer step, so optimizer steps
alone are not a compute-matching criterion.

Validation performed: frozen CPU and MPS FP32 runs, Ruff, pytest
(71 passed; 12 accelerator skips) and notebook cell execution.
