# Conditional molecular completion

The starting point is binary M0 at commit `2d16a51`. The current JS-Structural
variant is the reference joint Transformer plus differentiable degree, triangle
and common-neighbor features. All milestones use this encoder and the original
final-step supervision. JS-Core remains selectable.

We use the bond class ordering from
[DiGress QM9 preprocessing](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/datasets/qm9_dataset.py)
and its [molecular graph representation](https://arxiv.org/abs/2209.14734).
Connectivity, sanitization and conditional reconstruction are reported separately.
Our adapter reads sanitized TorchMolecule SMILES; the reference reads SDF,
and aromatic annotations can differ from a Kekulé SDF representation.
Atoms are the four heavy elements C/N/O/F, with hydrogens implicit.
We retain one of five pair categories: none, single, double, triple, aromatic.
Diagonal and padded pairs have zero dense channels. No split is reordered
and the same sampler removes bonds from binary adjacency in every milestone.

| Milestone | Context | Editable state | Supervision |
|---|---|---|---|
| M0 | Binary observed adjacency C | One logit per unordered pair, sigmoid | Masked, unweighted BCE |
| M1 | C plus four observed-only bond-type channels | Same as M0 | Same as M0 |
| M2 | Same typed context as M1 | K logits per pair, softmax | Masked, unweighted categorical CE |
| M3 | Same typed context, possibly different corruption | Reuse M2 and search over restarts | Evaluation only |

An unobserved pair has a zero observation indicator and all four observed
bond channels set to zero. A missing positive and a true negative share
that representation. M1 changes only the edge embedding inputs.
M2 adds all K candidate channels to the embedding and scalar readout.
The structural encoder uses bond-existence marginal A = 1 − P(no bond)
with padded and diagonal positions cleared. It never uses target bond
orders. M2 uses five classes for QM9. For categorical scores z, the
binary existence logit is logsumexp(z[1:]) − z[0]. Use that logit for
binary AP, ROC-AUC and BCE. CE and BCE measure different objectives.
Macros exclude classes with zero target support, and undefined per-class
precision/recall values are stored as null. Category accuracy on true
missing bonds counts unrecovered bonds as incorrect. The conditional
type metric includes only true missing bonds predicted as present.

The inner optimizer still applies z ← z − α∇z E after each energy call.
The outer loss differentiates through every training step. Under
Gaussian softmax initialization the expected bond existence is 4/5, while
the sigmoid baseline starts at 1/2. The optional training prior adds
log of a smoothed expected class distribution to Gaussian logits.
The estimate integrates over uniform positive-edge removal in the
training split. It uses no validation/test labels. Adding a constant
to a categorical logit vector leaves its simplex unchanged; no explicit
centering is applied.

```mermaid
flowchart LR
    O["Observed graph"] --> I["Binary or typed context"]
    Z["Packed logits"] --> P["Sigmoid (M0/M1) or softmax (M2)"]
    P --> I
    I --> E["Same joint encoder and scalar pair energy"]
    E --> G["Gradient with respect to candidate logits"]
    G --> Z
    Z --> L["Final masked BCE or CE"]
```

M2 landscape controls use the same relaxed confidence margin for each
class. The incorrect topology aims to preserve the target bond-count
and class histogram, using available nonedges first. Wrong-type controls
keep topology and cycle bond labels. These targets enter diagnostics
after refinement. Binary metrics on M2 threshold existence probabilities;
the primary categorical and molecular decoding uses class argmax, which
can disagree with the binary marginal decision.

```mermaid
flowchart LR
    C["Fixed atoms and observed bond classes"] --> R["Independent initialized candidates"]
    R --> S["K continuous EBT updates per restart"]
    S --> A["Minimum scalar energy across M restarts"]
    A --> D["Categorical argmax, restore observed classes"]
    D --> V["RDKit validity, connectivity and reconstruction"]
```

The optional structured mask samples a connected node subset by adding
one random boundary node at a time, then retains all induced target
bonds. Its rate argument specifies the complement of the retained node
fraction. For random corruption it specifies the fraction of target
bonds to remove. The atom inventory is fixed, including atoms outside the
substructure. RDKit sanitizes the entire decoded graph without removing
components or fixing invalid bonds. Atom categories omit formal charges
and stereochemistry, so canonical comparisons are unlabeled with respect
to stereo and some source molecules cannot be reconstructed by this
representation. We use successful sanitization and explicit connectivity
rather than an explicit-hydrogen valence stability rule.

Restart selection uses energy alone. First/random and oracle validity or
exact-target comparisons are diagnostics. The verifier compares valid
and invalid candidates within the same graph and bond-count group and
also reports a pooled validity AUROC. The latter can reflect density
and graph identity. The profiling sample times inference after warm-up,
with synchronized updates and the final scalar ranking call. RDKit
processing is timed separately. The shared trajectory is a diagnostic
computation and is distinct from the deployment-time sample.

## Commands on Apple MPS

```bash
conda activate "$PWD/.conda-env"
export VIRTUAL_ENV="$CONDA_PREFIX"
uv sync --active --locked
uv run --active --locked pytest -q

REFERENCE=artifacts/graph-ebt/reference-main-20261207-134052
caffeinate -dimsu bash scripts/run_molecular_controls.sh "$REFERENCE" \
  "artifacts/graph-ebt/molecular-controls-$(date +%Y%m%d-%H%M%S)" mps

PILOT="artifacts/graph-ebt/molecular-pilot-$(date +%Y%m%d-%H%M%S)"
caffeinate -dimsu bash scripts/run_molecular_pilot.sh "$PILOT" mps

caffeinate -dimsu uv run --active --locked python -m graph_energy.molecular_reconstruction \
  --checkpoint "$PILOT/m2/selected.ckpt" --accelerator mps \
  --output "$PILOT/scaling" --rates 0.1 0.2 0.4 0.6 \
  --steps 0 1 2 3 4 8 16 32 64 --restarts 1 2 4 8 16 --limit 32
```

The pilot uses 1,000 molecules, 20 epochs, seed 42, three training updates
and step size 1.0. Choose budget using validation AP and freeze it for
the test. For a larger exploratory matrix, use the same YAML schema with
10,000 molecules, 50 epochs and seeds 42/43/44, and keep settings
paired per seed. The prior 10,000-molecule test artifacts and these pilots
are exploratory for decisions made after viewing the old results.
A final confirmatory study requires a prospectively frozen untouched
cohort and selection protocol.

Set `MOLECULAR_PILOT` to an artifact directory and open
[M1](../notebooks/m1_bond_aware_binary.ipynb),
[M2](../notebooks/m2_categorical_bond_completion.ipynb),
[M3](../notebooks/m3_conditional_molecular_reconstruction.ipynb), or the
[consolidated comparison](../notebooks/molecular_completion_comparison.ipynb).

## Prospective cohort and larger runs

The manifest generator excludes the union of eligible molecules selected by
the declared baseline populations. The default excludes the first 10,000
eligible QM9 molecules for each of seeds 42/43/44, which also excludes their
smaller pilot prefixes. It is an untouched cohort relative to those declared
Graph-EBT runs. Include additional exposed populations in the exclusion design
if using this to support a broader claim. The generated manifest contains
identifier strings and a SHA-256 digest and should stay in the artifact store.

```bash
uv run --active --locked python scripts/reserve_molecular_cohort.py \
    artifacts/graph-ebt/molecular-reserved-cohort.json

uv run --active --locked graph-ebt evaluate --accelerator mps \
    --checkpoint "$PILOT/m2/selected.ckpt" --profile \
    --evaluation-manifest artifacts/graph-ebt/molecular-reserved-cohort.json \
    --output "$PILOT/reserved-m2"
```

The same `--evaluation-manifest` flag is supported by conditional
reconstruction. Open it for evaluation only after freezing the model,
threshold, budgets and analysis. Larger exploratory runs can be configured
with `MOLECULAR_SAMPLES=10000 MOLECULAR_EPOCHS=50 MOLECULAR_SEED=42`
before the pilot launcher, using a distinct directory for each seed.

## Binary inference step-size control

The sweep reuses the fitted JS-Structural checkpoints. All numbers below
are means on the three validation seeds. Each row selects one common
inference budget from its AP curve; this is an inference-only sweep.

| Step size | Selected budget | Validation AP | Fraction with energy decreasing on update 32 | Fraction of binary predictions changing on update 32 |
|---:|---:|---:|---:|---:|
| 0.25 | 32 | 0.2258 | 0.996 | 0.00015 |
| 0.5 | 12 | 0.2275 | 0.936 | 0.00074 |
| 1.0 | 3 | 0.2310 | 0.526 | 0.00485 |
| 2.0 | 4 | 0.1661 | 0.519 | 0.02649 |

Smaller updates make the late trajectory more often descend and reduce
binary changes. They reach slightly lower best validation AP and need
more updates. At step size 2.0, continued binary changes and lower AP
suggest a less stable trajectory. These diagnostics do not establish
a periodic cycle. The pilot retains the reference step size 1.0 and three
training updates.

## Binary matched-encoder control

The original 10,000-molecule exploratory comparison was verified against
its stored test CSVs. Mean test AP is 0.1670 (E1), 0.2102 (JS-Core),
0.2152 (Direct-Core), 0.2223 (JS-EdgeValue) and 0.2340 (JS-Structural).
The new Direct-Structural control used the same three seeds, model options,
dataset and 50-epoch budget as JS-Structural.

| Binary JS-Structural | Test AP (mean ± sample SD) | Mean test BCE | Mean fit (s) | Mean profiled ms/graph |
|---|---:|---:|---:|---:|
| EBT at 3 steps | 0.2340 ± 0.0041 | 0.2165 | 1,281.15 | 0.834 |
| Direct at 1 forward | 0.2366 ± 0.0061 | 0.2125 | 256.68 | 0.143 |

EBT minus direct AP per seed was +0.0020, +0.0002 and −0.0100. These results
support an effect of structural features without establishing a performance
advantage for iterative inference. The direct baseline fit took roughly one
fifth the time and its measured inference latency was about one sixth as long.
Artifact root: `artifacts/graph-ebt/molecular-controls-20261207-173912`.

M0 and the typed variants share molecule order and fixed validation/test
corruptions. Training corruptions remain dynamic. Training draws may diverge
across architectures because parameter initialization consumes different
random numbers. Equal epochs are the primary comparison. A matched
wall-clock training study remains separate.

## Exploratory M1 pilot

The run is under `artifacts/graph-ebt/molecular-pilot-20261207-174515`.
The original M0 checkpoint matches the pilot configuration and was reused.

| Model | Frozen K | Validation AP | Test AP | Test BCE | Fit (s) | ms/graph |
|---|---:|---:|---:|---:|---:|---:|
| M0 EBT | 4 | 0.1610 | 0.1961 | 0.2323 | 50.42 | 1.504 |
| M0 direct | one forward | 0.1713 | 0.2000 | 0.2304 | 11.27 | 0.162 |
| M1 EBT | 8 | 0.1906 | 0.2180 | 0.2342 | 51.13 | 2.925 |
| M1 direct | one forward | 0.1778 | 0.2115 | 0.2271 | 12.31 | 0.193 |

With three test updates, M0 and M1 were almost tied at 0.1970 and 0.1973
AP. At eight, M1 reached 0.2180 and M0 had 0.1933. The direct predictor
also improved with typed observations, from 0.2000 to 0.2115. The EBT
ranking advantage over typed direct was small in the single seed and
came with higher BCE and about 15 times the inference latency. Exact
binary recovery at the default threshold was zero for all four models.
At relaxed logit scale 4, M1 ranked the correct graph below the context
on 2% and below a matched-density incorrect candidate on 78%, versus
3% and 82% for M0. The ranking improvement does not carry over to these
energy-ordering controls.

The reference encodes absent edges in channel zero after dense conversion
and clears diagonal channels. Our target follows that convention, with a
separate observed-edge mask for completion. The paper's conditional
generation freezes a subgraph within a generative procedure. Our protocol
keeps the entire atom inventory fixed. The reference code also computes
some validity and uniqueness summaries after extracting fragments; our
primary metrics sanitize and retain the whole graph. See the upstream
[dense conversion](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/utils.py),
[molecular evaluation](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/analysis/rdkit_functions.py),
and [conditional experiment](https://arxiv.org/html/2209.14734#A5).

## Exploratory M2 pilot

The expected class counts on editable training pairs were about
19,870 no-bond, 1,200 single, 115 double, 44 triple and 203 aromatic.
Thus no-bond accounts for about 92.7% of supervised pairs. Overall
categorical accuracy near that value provides weak evidence of bond
recovery. Inspect supported-class confusion matrices and bond-only F1.

| M2 model | Frozen K | Validation AP | Test binary AP | Test binary BCE | Test CE | Fit (s) | ms/graph |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian EBT | 8 | 0.1572 | 0.1876 | 0.2465 | 0.3396 | 50.85 | 2.978 |
| Direct | one forward | 0.1802 | 0.2137 | 0.2281 | 0.2715 | 12.62 | 0.238 |
| Training-prior EBT | 32 | 0.1812 | 0.1812 | 0.2304 | 0.2954 | 50.44 | 11.680 |

Gaussian M2 recovered only 2 of 198 true missing bonds by categorical
argmax at the chosen budget, with one correct type. The other two models
recovered none. Exact categorical reconstruction was zero. In the
scale-4 controls Gaussian M2 favored the correct bond categories over
wrong categories at fixed topology in 94% of graphs, and favored the
correct topology over the same-density incorrect topology in 74%.
It favored the correct target over the observed context in 0%. The
categorical representation exposes sensitivity to bond types, while the
under-completion failure remains. Training-prior initialization improved
validation AP and test CE relative to the Gaussian run at their frozen
budgets, but did not improve test binary AP.

## Exploratory M3 pilot

Each condition evaluates the same subset of 24 test graphs. K is
0/1/3/8 and M is 1/2/4. The table uses K=8, M=4 and minimum-energy
selection. The prior row changes only the initialization of the same
Gaussian-trained M2 checkpoint.

| Corruption and initialization | Sanitized | Connected | Valid and connected | Exact | Valid alternatives |
|---|---:|---:|---:|---:|---:|
| Random 10%, Gaussian | 17/24 | 14/24 | 7/24 | 0/24 | 7/24 |
| Random 20%, Gaussian | 16/24 | 3/24 | 2/24 | 0/24 | 2/24 |
| Random 40%, Gaussian | 14/24 | 0/24 | 0/24 | 0/24 | 0/24 |
| Random 60%, Gaussian | 14/24 | 0/24 | 0/24 | 0/24 | 0/24 |
| Retain connected substructure, node rate 40%, Gaussian | 15/24 | 0/24 | 0/24 | 0/24 | 0/24 |
| Random 20%, training-prior initialization | 15/24 | 3/24 | 1/24 | 0/24 | 1/24 |

At 20% corruption with Gaussian initialization, increasing M from one to
four at K=8 changed valid-and-connected outputs from 1/24 to 2/24,
while binary AP fell from 0.2157 to 0.1975. Profiled EBT latency rose
from 3.24 to 12.56 ms/graph. The prior produced 4/24 with the first
restart and 1/24 after minimum-energy selection from four. An external
validity oracle could select 8/24 in that prior condition. These effects
do not establish consistent improvement from increasing compute.
At K=8 there were no same-density valid/invalid restart pairs in the
Gaussian 20% condition, and only two in the prior condition. Conclusions
about an energy verifier under density control remain pending.

## Verification and further work

The full native suite passed 51 tests. CPU and MPS Lightning smoke runs
completed for both new training tasks. On a fixed tiny example, M1 BCE
went from 0.713773 to 0.000026 and M2 CE from 1.504353 to 0.296968.
The four notebooks were executed against the saved artifact directories.

The next comparison should replicate the M1 eight-step AP effect on
additional seeds at a common inference budget, alongside M1-Direct.
For M2/M3, the gap between the first restart, energy selection and
the external validity oracle motivates a larger density-matched
verification study before extending the search budget. The reserved
cohort has 1,000 molecules and SHA-256
`b1b0b0d90c207e4ad5b3123996b1ce7fdb40a266cd73d2f66d2721063138e837`.
It was reserved but not scored. The full multi-seed molecular training
matrix and the K=64, M=16 scalability sweep were left pending.
