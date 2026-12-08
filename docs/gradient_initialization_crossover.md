# Categorical initialization crossover

The two M2 checkpoints were each evaluated with Gaussian logits and
Gaussian logits shifted by the same saved training class prior. The
weights and step size stayed fixed in each within-checkpoint comparison.
The four runs used the same first 100 validation graphs, corruption and
base Gaussian draws. Initial pair probabilities match exactly across
checkpoints for each initialization. No test cases were used.

| Training init | Inference init | Initial positive tangent, true / false | Binary AP at 3 / 8 / 32 | Categorical CE at 3 / 8 / 32 |
|---|---|---:|---:|---:|
| Gaussian | Gaussian | 4.0% / 2.2% | 0.1311 / 0.1571 / 0.1506 | 0.3714 / 0.3596 / 0.3968 |
| Gaussian | Prior | 22.5% / 8.9% | 0.1338 / 0.1472 / 0.1395 | 0.3357 / 0.3461 / 0.3761 |
| Prior | Gaussian | 71.0% / 66.5% | 0.0707 / 0.0730 / 0.0733 | 1.9968 / 2.1363 / 3.0144 |
| Prior | Prior | 59.5% / 33.6% | 0.1654 / 0.1655 / 0.1824 | 0.3099 / 0.3015 / 0.2900 |

The inference prior changes the initial direction of the Gaussian-trained
checkpoint, but does not reproduce the prior-trained checkpoint's ranking.
For the prior-trained checkpoint, a dense initialization gives a high
positive tangent rate for both true and false edges. False-edge existence
is still 0.717 on average at step 8, compared with 0.067 with the same
weights and the prior initialization. An absolute positive-direction
rate cannot establish discrimination. This is a crossover of two fitted
checkpoints on one validation split, not a multi-seed training ablation.

```bash
BASE=artifacts/graph-ebt/molecular-pilot-20261207-174515
OUT=artifacts/graph-ebt/gradient-crossover-repeat
for model in m2 m2-prior; do
  for init in gaussian training_prior; do
    uv run --active --locked python -m graph_energy.local_gradient \
      --checkpoint "$BASE/$model/selected.ckpt" --initialization "$init" \
      --output "$OUT/$model-$init"
  done
done
```

Measured CSVs and comparison plot: `artifacts/graph-ebt/gradient-crossover.C5IcVOWf`.
