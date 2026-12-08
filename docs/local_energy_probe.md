# Single-bond energy probe

On 100 validation graphs (seed 42, exploratory 1,000-molecule pilot), keep every
observed bond fixed. Represent every unknown pair by the same relaxed no-bond
state. Change just one pair from that state to a comparably confident bond.
The binary probe changes its logit from minus margin to plus margin. The
categorical probe moves the margin from the no-bond class to the proposed
class. Compare all missing bonds with all true nonedges on the same molecule
and, for categorical models, with the same proposed bond type. Target labels
only define these offline probes. Means give equal weight to molecules and
equal weight to compared types within each molecule. Ranking counts ties as
half a win with tolerance 1e-5.

| Model, margin 4 | Mean true ΔE | Mean false ΔE | True ΔE < 0 | False ΔE < 0 | True ranked lower, ties half |
|---|---:|---:|---:|---:|---:|
| M0 | +6.414 | +10.782 | 6.0% | 1.9% | 70.9% |
| M1 | +7.473 | +12.148 | 4.5% | 0.8% | 72.0% |
| M2 Gaussian | +11.699 | +15.026 | 0.0% | 0.0% | 71.9% |
| M2 training prior | +5.789 | +9.123 | 1.5% | 0.3% | 73.2% |

Mean penalties for both probe classes are positive at all tested margins
(1, 2, 4 and 8). The ordering signal therefore coexists with a preference
against adding a bond to the relaxed context. This is a finite perturbation,
so it does not determine the infinitesimal gradient or behavior at arbitrary
states along a rollout. Compare energies within a given checkpoint.

```bash
BASE=artifacts/graph-ebt/molecular-pilot-20261207-174515
OUT=artifacts/graph-ebt/local-energy-repeat
for model in m0 m1 m2 m2-prior; do
  uv run --active --locked python -m graph_energy.local_energy --accelerator cpu \
    --checkpoint "$BASE/$model/selected.ckpt" --output "$OUT/$model"
done
```

Measured raw CSVs, plots and hardware metadata are in
`artifacts/graph-ebt/local-energy.qWwos0wP`.
