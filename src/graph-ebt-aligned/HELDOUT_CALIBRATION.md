# Held-out calibration of Graph-EBT S2 bond decoding

## Protocol

B0 and B2 are the last checkpoints of the matched 10-epoch MPS FP32
runs in [the earlier study](BALANCED_CE_10_EPOCHS.md). The frozen direct
predictor is the typed seed-42 checkpoint from the warm-start study.
This analysis replays the saved checkpoint dynamics on CPU FP32 with
the same initial logits and deterministic validation corruptions. No
training, architecture, objective, or refinement changes are involved.

The 1,000 validation molecules are stratified jointly by atom count and
missing-bond count. Each stratum is permuted with NumPy seed 20261222
and divided into two halves. Odd remainders are randomly allocated
to make exactly 500 calibration and 500 evaluation molecules.
`split.csv` records validation indices and SHA-256 fingerprints of the
typed molecular representation. Both index and representation sets are
disjoint. All checkpoints receive the same observed graphs and labels.
The test dataset is never materialized or scored.

Each threshold is fit independently from calibration scores at each
budget. The primary operating point maximizes calibration F1 over
thresholds and steps, breaking step ties toward fewer steps and
threshold ties toward higher scores. Nominal FP operating points maximize
recall on calibration subject to the budget, with the same tie rules.
The option to suppress every candidate is explicit. Evaluation curves
apply the grid of empirical calibration quantiles to the evaluation
half and are descriptive. All calibration policies are frozen before
computing evaluation metrics.

B0 and B2 supply raw recurrent scores, even when the update uses the
post-softmax gradient. The presence score is the log-sum-exp of the four
bond logits minus the no-bond logit. Its sigmoid matches the summed bond
probability of a single softmax to numerical precision. All metrics
count each valid unknown unordered pair once. Bootstrap intervals use
5,000 paired resamples of the 500 evaluation molecules with thresholds
and steps frozen. They measure evaluation-sample uncertainty for these
checkpoints and split.

The 10-epoch evaluation uses `last.ckpt`. Earlier experiments used the
whole validation for optional best-CE checkpoint selection, comparisons
of objectives, and decisions about which two arms to extend. The frozen
direct model and historical cutoff also come from earlier development.
The new split controls reuse of evaluation labels for current threshold
and step selection. It is not a new independent development or test set.

## Primary result

All numbers below are computed on the 500 evaluation molecules. The
no-bond control has 979 missing bonds, or **1.958 errors per molecule**.

| Model | Selected step | Cutoff | Recall | F1 | Correct types / graph | Wrong types / graph | False bonds / graph | Typed errors / graph | Typed / connectivity exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | 4 | -1.44052 | .2594 | .1949 | .432 | .076 | 2.746 | 4.272 | 1 / 2 |
| B2 | 2 | .71790 | .3973 | .2716 | .588 | .190 | 2.992 | 4.362 | 2 / 3 |
| Direct | 0 | -1.66700 | .5097 | .3376 | .866 | .132 | 2.956 | 4.048 | 1 / 4 |

B2 minus B0 improves recall by **13.79 percentage points** (95% CI
[10.70, 16.91]) and F1 by **0.0767** ([.0588, .0949]). Typed error
changes by **+0.090** per molecule ([-.092, .280]). Typed exact changes
by **+0.2 percentage points** ([-.4, .8]). B2 recovers .156 more
correct types per graph, but incurs .246 more spurious edges. The
per-molecule check verifies
`errors - no_bond_errors == false_bonds - correctly_typed_recovered_bonds`.
The net excess relative to no bond is 2.314 for B0, 2.404 for B2 and
2.090 for the direct predictor. The fractions of molecules individually
improved over no bond are 1.8%, 3.0% and 3.6% respectively.

The secondary fixed-step-3 maximum-F1 comparison favors B2 on typed
errors, 4.160 versus 5.586, a paired difference of -1.426
([-1.654, -1.190]). These are different operating points from the
primary step selection. The minimum-typed-error rule for B2 chooses
no bond at every step. For B0 at step 2 it gives 1.960 evaluation
errors. For the direct predictor it gives 1.946.

## False-positive trade-off

Each cell gives **realized false positives per molecule / recall** using
the threshold and step fit under the nominal calibration budget.

| Nominal calibration FP | B0 | B2 | Direct |
|---:|---:|---:|---:|
| .10 | .102 / 2.25% | .122 / 4.09% | .106 / 6.44% |
| .25 | .284 / 4.19% | .366 / 9.50% | .258 / 11.75% |
| .50 | .516 / 6.44% | .678 / 14.20% | .520 / 19.10% |
| 1.00 | 1.102 / 13.59% | 1.202 / 20.63% | 1.140 / 28.19% |
| 2.00 | 1.988 / 21.25% | 2.112 / 31.26% | 2.060 / 39.33% |

B2 recovers more bonds at all five nominal budgets, with a higher
actual false-positive rate at each. Even with a conservative comparison
across budget rows, B2 at .366 realized false bonds recovers 9.50%,
versus B0 at .516 recovering 6.44%. The frozen direct predictor has
better recall at all nominal budgets with fewer actual false positives
than B2. At the .50 nominal operating point, B2 adds .162 false bonds
([.074, .248]) and recovers .088 more correct types per graph than B0;
the difference in typed errors is +.074 ([-.012, .160]). The
`selected.csv` file includes type errors, precision, and both
exact-match measures for each operating point.

## Refinement and molecule strata

At step 3 B2 achieves AP .1977 versus .1357, MRR .4644 versus .3750,
Hits@1 .258 versus .190, and oracle recall .242 versus .166.
CE is .7725 versus .3818. The direct predictor has AP .2919, MRR .5483
and oracle recall .2917 at step 0. For B2 most of the AP improvement
happens by step 2 (.1977 against .0755 at initialization). At step 32,
AP is .1970 and oracle recall is .237. Keeping B2's step-2 cutoff fixed
yields F1 .2716 at step 2 and .2690 at step 32. Recalibration at each step
also fails to show a consistent long-refinement gain.

At the primary operating point, B2 raises recall from 43.5% to 78.3%
for the 23 molecules with one missing bond and from 25.6% to 38.7%
for the 475 with two. Only two molecules have three or more, so that
stratum cannot support a comparison. The increase in recall does not
lower mean typed error in the first two strata. Among the 33 true
triple bonds, B2 recovers connectivity on 30 but types none correctly.
The direct predictor types 11 correctly. `strata.csv` also reports
results by atom count, number of unknown pairs and observed connected
components. Rare strata and multiple comparisons are descriptive.

## Decision and artifacts

The held-out half confirms a ranking advantage and an F1 advantage,
but the primary choice does not reduce typed errors. Even the
fixed-three-step improvement leaves typed errors above the no-bond
control. Prioritize a diagnosis of edge representations and the
energy readout, especially bond-type discrimination, before allocating
50 epochs to both arms. No longer training was started.

Outputs are under `artifacts/ebt-sparse-heldout-calibration/seed-20261222/`.
The executed [analysis notebook](notebooks/ebt_sparse_analysis.ipynb)
includes the evaluation curves, FP operating points, step trajectories
and bootstrap. Ruff and pytest passed (60 passed, 12 accelerator skips).
Checkpoint SHA-256 hashes were checked at the start and end of the run.
