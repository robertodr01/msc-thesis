# Direction of gradient-based bond refinement

The probe uses the same 100 validation graphs (seed 42) as the finite
single-bond probe and the existing pilot checkpoints. For an editable pair
with binary existence logit s and gradient g of summed graph energy,
the reported tangent is ds(z - t g)/dt at t=0. In the binary case s=z,
so this is -g. In the categorical case s=logsumexp(z[1:])-z[0],
so the tangent is g[0]-sum(softmax(z[1:])*g[1:]). Positive values favor
increasing marginal bond existence. The CSV also records the exact change
in s at the configured step size, which is not identical to the tangent
in the categorical case. Fractions average within each molecule first.

The context probe uses the same anchor convention as the finite test.
The binary context starts with logits -m and the categorical context
with logit m on class zero and zero elsewhere. The same numerical
margin therefore implies different binary marginal probabilities.
The rollout uses each checkpoint's configured initialization and step
size, with fixed validation noise. A row labeled step 3 describes the
direction of the proposed update from step 3 toward step 4.

| Checkpoint | True-edge tangent positive at context margin 4 | Mean true logit update there | Positive at rollout start | Positive at rollout step 3 |
|---|---:|---:|---:|---:|
| M0 | 79.5% | +0.0468 | 1.5% | 39.5% |
| M1 | 76.0% | +0.0596 | 2.0% | 40.0% |
| M2 Gaussian | 38.5% | -0.0533 | 4.0% | 29.5% |
| M2 prior | 79.0% | +0.2412 | 59.5% | 62.5% |

The finite addition is usually uphill even where the tangent points toward
a small increase. The two measurements are compatible with a low-confidence
minimum along the addition path. They do not measure where that minimum lies.
On M2 Gaussian's ordinary trajectory, 96.0% of true missing edges initially
have a negative existence direction. The mean respective step-0 probabilities
for true and false edges are 0.796 and 0.806, falling to 0.117 and 0.076 at
step 3. M2 prior shows a stronger direction, but also has a different trained
energy and a different initialization. Their difference does not isolate
the causal role of initialization. These are exploratory one-seed results.

```bash
BASE=artifacts/graph-ebt/molecular-pilot-20261207-174515
OUT=artifacts/graph-ebt/local-gradient-repeat
for model in m0 m1 m2 m2-prior; do
  uv run --active --locked python -m graph_energy.local_gradient --accelerator cpu \
    --checkpoint "$BASE/$model/selected.ckpt" --output "$OUT/$model"
done
```

Measured CSVs and plots are under `artifacts/graph-ebt/local-gradient.eWuO6NS5`.
