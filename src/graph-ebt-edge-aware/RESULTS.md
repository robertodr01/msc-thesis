# Edge-aware S2 results

All molecule-level comparisons use seed 42. The held-out analysis
reconstructs the saved 500/500 validation split using molecular
fingerprints and fits the cutoff and refinement budget on calibration.
No test-set evaluation was used.

## Frozen factorial

For the 50-epoch B2 checkpoint, calibration AP at step 3 is .2211
with RMSNorm and energy alpha, .1950 with RMSNorm removed, .1196
with energy scaling removed and .2068 with both removed. For B0
the corresponding values are .1811, .0710, .1097 and .1673.
D3 is the best B2 intervention on calibration AP among the ablations
and motivates E4. These are frozen interventions, so a lower score
does not identify the effect of training without that mechanism.

## Safety and optimization checks

Ruff passed. The repository suite has 70 passed and 12 skipped for
accelerators unavailable to the pytest process. Separate CPU FP32 and
MPS FP32 E3 smoke runs both completed with 37 inner updates over
14 batches, 14 higher-order calls and 26 replay hits. Local alpha was
actually used, spanning about .489–2.074 in both smoke traces. CPU
epoch-boundary resume reproduced model, optimizer, RNG, replay and
step counters exactly. On 32 fixed molecules with fresh draws,
step-3 AP after 100 updates was .209, .325 and .341 for E0, E1 and E3.
At the common historical threshold, all three had zero exact matches.
This demonstrates optimization progress rather than complete memorization.

## Two-epoch CPU pilot

All variants used 500 optimizer steps. The row at step 3 uses the
evaluation half. The no-bond reference is 1.958 errors per molecule.
The low-FP rule chooses the step and threshold under a nominal .05
calibration budget; the table gives the realized evaluation FP.

| Arm | AP at 3 | Recall low FP | Realized FP | Errors, calibration min-errors |
|---|---:|---:|---:|---:|
| E0 | .1363 | .51% | .040 | 1.958 |
| E1 | .1730 | 1.02% | .068 | 1.958 |
| E2 | .1868 | 2.04% | .100 | 1.958 |
| E3 | .1856 | 1.63% | .080 | 1.958 |
| E4 | .1796 | .92% | .052 | 1.992 |
| E5 | .1292 | .61% | .046 | 1.960 |
| E1 width 48 | .1790 | 1.43% | .048 | 1.958 |

E0 has 80,968 backbone parameters, full-width E1–E5 have 149,136,
and E1 width 48 has 84,976. RMSNorm adds five trainable scales when
enabled. Training wall times were about 15 s for E0, 38 s for the
concurrent full-width E1/E2/E3/E5 arms, 27 s for E4 and 27 s for
width 48. Contention differed and these times describe the measured
runs rather than a controlled throughput benchmark.

At the low-FP operating point, E3's 16-candidate pool reaches
2.016 errors under minimum energy and 1.972 under oracle, with
energy pairwise preference accuracy .534. A separate budget sweep
shows that the number of distinct decoded graphs per molecule drops
from 1.656 at one step to 1.108 at four steps and 1.062 at sixteen
steps, out of 16 proposals each time. Mean pairwise Hamming counts
drop from .153 to .030 and .023. The Jensen–Shannon divergence drops
from .00290 to .00023 and .00025. This is collapse of decoded proposal
diversity, alongside much smaller continuous differences.

## Ten-epoch MPS FP32 confirmation

E0 and E2 trained from scratch for 2,500 updates, in 133.4 and 201.8
seconds respectively. The same 500 evaluation molecules give:

| Metric | E0 | E2 |
|---|---:|---:|
| AP at step 3 | .1977 | .2424 |
| MRR at step 3 | .4644 | .5265 |
| AP at step 32 | .1970 | .2420 |
| F1 at calibration-selected F1 operating point | .2716 | .3107 |
| Typed errors at that operating point | 4.362 | 3.664 |
| Typed errors with calibration min-errors | 1.958 | 1.966 |
| Recall at nominal .05 FP | 1.74% | 2.76% |
| Realized FP at nominal .05 | .044 | .054 |

E2 confirms a ranking advantage and reduces errors at the F1
operating point relative to E0. Neither beats no bond under the
calibrated min-errors policy. The E2 AP peaks near step 2 and remains
flat to 32. At low FP, E2's 16-candidate pool allows an oracle to
reach 1.904 errors compared with 1.948 for E0. Minimum energy gives
1.998 for E2 and 2.016 for E0, while E2 pairwise preference accuracy
is .456. The pool contains some useful alternatives which its energy
selector fails to recover reliably. Different checkpoints can choose
different refinement budgets in calibration; these pools used E2 step 1
and E0 step 2. A 50-epoch edge-aware run was not started.

The width-matched signal supports further architecture investigation.
The pilot does not establish an advantage for local over global alpha.
A next comparison should hold the edge backbone fixed and investigate
energy selection and type discrimination with prespecified low-FP
operating points before committing to a 50-epoch budget.

## Seed 42 extension

E2 continued from its epoch-10 checkpoint to 12,500 AdamW updates.
E0 reuses the matched B2 checkpoint at 50 epochs. On the fixed 500
evaluation molecules, step-3 AP is .3044 for E2 and .2133 for E0.
At the nominal .05 FP operating point both incur .068 realized false
bonds per graph. E2 recalls 5.01% versus 1.63% for E0 (1.936 vs 2.006
typed errors). The E2 min-errors policy has 1.934 typed errors versus
1.958 for no bond, recovering 55 correctly typed bonds and adding 43
false bonds across 500 graphs. The original seed-42 results are
exploratory. Source: artifacts/ebt-edge-aware/mac-extension-2.

E3 is a separate ten-epoch ablation. Its step-3 AP is .2407 compared to
.2424 for E2. At nominal .05 FP both recall 2.76%, with .062 and .054
realized FP per graph respectively. E2 at 50 epochs reaches AP .3021
by step 2 and .3039 at step 32. At low FP, its 16-proposal energy
selector scores 1.932 errors, versus 1.920 for the oracle.
