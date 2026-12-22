# System 2 pilot on QM9 validation

All primary runs use seed 42, 8,000 train and 1,000 validation molecules,
two epochs from scratch on CPU FP32, 500 optimizer steps, and the same
deterministic Gaussian initial proposals at validation. The supervised test
cohort was untouched. Source runs live in
`artifacts/ebt-s2-alignment/cpu-final-A0` through `cpu-final-A6`.

| Arm | Errors at 3 | Errors at 32 | CE at 3 | CE at 32 | MRR at 3 | MRR at 32 | Exact at 32 / 1,000 | Replay / 16,000 visits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A0 | 11.825 | 5.397 | 1.2046 | 1.1557 | .268 | .279 | 0 | 0 |
| A1 | 12.116 | 4.587 | 1.1792 | 1.0609 | .253 | .280 | 0 | 0 |
| A2 | 11.904 | 4.624 | 1.1783 | 1.0002 | .251 | .287 | 0 | 0 |
| A3 | 11.849 | 5.471 | 1.6781 | 1.2185 | .286 | .311 | 1 | 0 |
| A4 | 13.093 | 6.275 | 1.6357 | 1.1868 | .288 | .293 | 0 | 117 |
| A5 | 2.362 | 2.291 | .4849 | .4848 | .188 | .149 | 0 | 117 |
| A6 | 1.956 | 1.956 | .4411 | .4411 | .358 | .356 | 0 | 117 |

A6's first deterministic step predicts zero new bonds on every validation
molecule. The count of missing bonds averages 1.956, so the no-bond
prediction alone gives 1.956 errors. At step 3 the model predicts three
new bonds across the 1,000 molecules, including one wrong type and one
spurious edge. At the 3-step budget, energy falls relative to step 2 on
88.6% of graphs, and 0.23% of that group improve their discrete error.
At step 32 the typed exact match count remains zero. Stochastic A6 has
1.959 errors at step 3 and 1.961 at step 32, with zero exact matches.

A1 and A2 produce fewer errors and lower CE at 32 steps than A0, but both
still substantially exceed the error count of the no-bond control. These
are single-seed pilots. A5 combines three mechanisms, and only 0.73% of
training examples in each replay arm use replay. Neither the effect of
the three-mechanism bundle nor the replay result identifies which
individual component would generalize across seeds or a longer budget.

In Gaussian self-verification at 16 proposals and three refinement steps,
the A0 pool has 8.874 errors under minimum energy, 8.944 under confidence,
11.763 under random selection and 7.965 under the oracle. In the A6 pool,
all four aggregate errors are 1.956 and no proposal yields exact match.
Near-identical discrete proposals limit what reranking can achieve.
On the eight shared direct-predictor proposals, errors are 3.485 for A0
energy, 3.159 for A6 energy, 2.068 for predictor probability and 1.765
for the oracle. A6 improves energy selection on this pool relative to A0,
with predictor probability still the stronger selector.

CPU and MPS smoke traces both show 37 updates in 14 batches, one
higher-order update per batch, and 26 replay uses among 102 visits.
Restarting a CPU smoke from the epoch-0 checkpoint with the schedule
enabled gave identical final weights, RNG, optimizer-group settings and
second-epoch traces compared with uninterrupted training.
