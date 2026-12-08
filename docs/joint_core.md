# JS-Core and JS-Extended

E1 comes from the remote Graph-EBT baseline at
`07ccbfe22d0a09fe9f6a2971c0f8253beab75016`. The joint reference is the
Transformer by Vignac et al., ICLR 2023, at DiGress commit
`bdfa10cdedc9e274c755ac17dc42d633ea8f5909`. The source review covered
`GraphTransformer`, `XEyTransformerLayer`, `NodeEdgeBlock`, `Xtoy`, `Etoy`,
`masked_softmax`, and the optional structural features. The attribution and
license are retained in [the reference notice](../licenses/graph-transformer-reference.txt).
[Paper](https://arxiv.org/abs/2209.14734) ·
[Pinned Transformer](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/models/transformer_model.py) ·
[Pinned layers](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/models/layers.py).

| Component | Original reference | JS-Core | JS-Extended |
|---|---|---|---|
| Inputs | Noisy categorical nodes and edges, global features | EBT adaptation: observable nodes, observed and candidate edge channels, valid node count | Adds optional differentiable degree, triangle, common-neighbor and graph statistics |
| Joint embeddings | Separate two-layer MLPs with activation after both projections | Preserved, with configurable widths and ReLU | Optional SiLU |
| Attention | Element-wise query/key products; additive and multiplicative edge FiLM; feature-wise destination softmax | Preserved. Safe handling of an empty node mask | Optional edge value projection in addition to the node values |
| Edge and node updates | Global FiLM on both streams; node-only values | Preserved | Same updates with optional edge messages |
| Global update | Linear projections of previous global and node/edge statistics, then sum and a two-layer MLP | Preserved. Statistics exclude padding | Optional mean and population variance |
| Layer order | Attention, residual, layer norm, separate feed-forward, residual, layer norm | Preserved in all three streams | Same ordering with optional SiLU |
| Edge symmetry | Symmetrize after input projection and after output head; ordered intermediate pairs and valid diagonal latents | Preserve ordered intermediate pairs and diagonal; symmetrize final latents for undirected scoring | Optional symmetrization after every block |
| Output | Denoising heads and output residuals | EBT adaptation: symmetric scalar pair readout and sum | Optional scalar global contribution |
| Task objective | Discrete generative diffusion | Fully unrolled continuous gradient descent and final-step BCE | Same EBT objective |

For batch size B and padded size N, the latent tensors are
`H[B,N,d_h]`, `F[B,N,N,d_e]`, and `G[B,d_g]`. Attention forms
`S[B,N,N,heads,d_h/heads]` using element-wise products scaled by
`1/sqrt(d_h/heads)`. The source and destination dimensions are ordered.
Edge FiLM transforms S before both the edge projection and the softmax
over destinations. The global update pools the **incoming** H and F,
including valid diagonal and both orientations for F, as in the source.
The default widths in this pilot are 64, 32 and 32. Feed-forward widths,
dimensions, and dropout are experiment choices, with zero dropout here.

The original pooling uses sample standard deviation over all slots. We
exclude padding, retain valid diagonal slots, return zero for empty sets,
and use zero standard deviation when count is below two or variance is
at most 1e-12. For positive variance above that floor, standard deviation
uses the original sample denominator. The floor keeps first and higher
derivatives finite around zero variance. Extrema use reductions that
distribute the gradient across tied entries. Masked softmax sets invalid
destination scores to negative infinity for nonempty graphs and gives empty
graphs zero aggregation. These adaptations are covered by padded/unpadded
and degenerate gradient tests.

The numerical test fixture stores weights, latent inputs and outputs from
the pinned upstream `NodeEdgeBlock(4, 3, 2, 2)` with Torch seed 22. It
compares node, edge and global outputs on an unpadded graph. The original
classes were executed with the upstream masking assertions stubbed, and the
two pooling-linear parameter names were translated. The test verifies
the attention block, while layer ordering and input embedding structure
are checked against the pinned source.

```mermaid
flowchart LR
    X["Observable nodes X"] --> H["Node embedding H"]
    C["Observed adjacency C"] --> F["Edge embedding F"]
    A["Relaxed candidate A"] --> F
    N["Valid node count"] --> G["Global embedding G"]
    H --> J["Joint blocks: feature-wise attention, edge FiLM, global pooling"]
    F --> J
    G --> J
    J --> R["Symmetric pair readout"]
    C --> R
    A --> R
    R --> E["Sum over valid unordered pairs"]
    E --> D["Gradient with respect to candidate logits"]
    D --> A
```

```mermaid
flowchart LR
    C["Observed context"] --> J["Same joint encoder; candidate equals context"]
    J --> L["Symmetric pair logits in one forward"]
    L --> B["Masked BCE against the target"]
```

Each inner step rebuilds A from one logit per unknown unordered pair and
runs the same energy network. The scalar head adapts E1 by adding the final
edge latent. It keeps E1's SiLU head and sum over unordered pairs. The
direct head uses only observable context. No target information enters
the encoder, and target-derived landscape anchors are evaluated after
inference. Dense feature-wise attention uses O(B N² d_h) intermediates per
layer, retained across training updates for double backward. Optional
structural features additionally use dense adjacency products with
O(B N³) work. MPS profiling measures sampled allocations only.

## Presets and repeatable run

`e1` selects the original architecture. `js-core` selects the reference
adaptation. `js-edge-value`, `js-structural`, `js-smooth`, `js-pooling`,
`js-global-energy` and `js-symmetry` each change one option relative to
Core. `js-extended` enables all six extensions. YAML
`model.encoder: joint_extended` enables the full set by default and supports
explicit per-option overrides. `--kind baseline` selects a direct head, which
has no global energy contribution. The existing `joint_structural`
identifier preserves the prototype from the
[earlier architecture comparison](joint_structural.md) and its checkpoints.

```bash
export VIRTUAL_ENV="$CONDA_PREFIX"
caffeinate -dimsu bash scripts/run_reference_pilot.sh \
  "artifacts/graph-ebt/reference-pilot-$(date +%Y%m%d-%H%M%S)" mps
```

The runner evaluates E1, Core and Direct-Core first. It then evaluates
EdgeValue and Structural separately. All runs use 1,000 molecules, seed 42,
20 epochs and three training updates. Checkpoints use validation AP at the
training horizon. A separate budget is frozen per model using validation
AP before testing. Test CSVs include every step from zero to 32. Profiling
uses synchronized deployment calls, separate from landscape diagnostics.

## Measured pilot on Apple MPS

The artifact root is `artifacts/graph-ebt/reference-pilot-20261207-133054`.
The [analysis notebook](../notebooks/graph_ebt_analysis.ipynb) reads the same
raw curves, profile measurements and matched molecule examples. These
are single-seed observations on 100 test graphs.

| Architecture | Parameters | Frozen inference budget | Validation AP | Test AP | Test BCE | Fit (s) | Inference (ms/graph) |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 75,728 | 32 | 0.0961 | 0.0966 | 0.4440 | 14.40 | 2.428 |
| JS-Core | 162,016 | 3 | 0.0998 | 0.0875 | 0.2582 | 40.71 | 0.863 |
| JS-Direct-Core | 162,017 | one forward | 0.0959 | 0.0916 | 0.2575 | 10.13 | 0.160 |
| JS-EdgeValue | 166,112 | 3 | 0.1618 | 0.1826 | 0.2398 | 42.96 | 0.965 |
| JS-Structural | 162,464 | 4 | 0.1610 | 0.1961 | 0.2323 | 50.42 | 1.451 |

JS-Core reached lower BCE than E1 and showed no AP advantage over E1
or the direct counterpart at the selected budgets. At three test updates,
E1 AP was 0.0972 and JS-Core AP was 0.0875. In the equal-initialization
synthetic test, homogeneous path and star node embeddings remain equal
within each graph under Core. The two extensions distinguish the tested
node environments and give different gradients to some editable pairs.
The path, star and cycle test does not characterize general expressivity.

With comparable relaxed logit magnitudes of 4, the fraction of targets
ranked below a same-density incorrect candidate was 54% for both E1 and
Core, 65% for EdgeValue and 82% for Structural. The fraction ranked below
the observed context was 2%, 0%, 0% and 3%, respectively. The extensions
improved matched-density discrimination while the preference for incomplete
graphs persisted. At the selected budget, 100% of Core and EdgeValue
binary predictions at threshold 0.5 matched the context. Structural
shows a different ranking without consistently overcoming that binary
failure mode. From step 3 to step 32, Structural AP fell from 0.1970 to
0.1905 and BCE rose from 0.2336 to 0.2489 as mean energy dropped further.

The fixed, non-homogeneous synthetic overfit reduced BCE from 0.696121
to 0.000004. CPU and MPS Lightning smoke fits finished in 0.090 and
0.843 seconds respectively, each with four optimizer updates. These
small fits include startup and are execution checks. The optional
combined JS-Extended, SiLU, pooling, global-energy and intermediate
symmetry configurations were kept out of the pilot. Confirmatory
multi-seed experiments are pending.
