# Edge-aware Graph-EBT architecture alignment

Pre-architecture local reference d7ce3e6 on graph-ebt-rwpe-typed.
The balanced-CE study was already saved in 6257d69, with earlier
references 8eed416 and bee2267. The 50-epoch measurements and
held-out tables are archived in the aligned module and its artifacts.

## Source and runtime comparison

| Component | Official NLP EBT | DiGress | Edge-aware QM9 | Difference and verification |
|---|---|---|---|---|
| Input and candidate | Observed embeddings and learned candidate projection are concatenated for causal attention. The shipped recipe leaves the probability-weighted vocabulary-table option disabled. | Separate node, edge and global inputs. | Project class probabilities with a bias-free linear layer, equivalent to weighting a learned five-row table. Concatenate observed type and presence. | The table is separate from atomic embeddings. No clean target enters the energy. |
| Node-edge block | Transformer over a sequence, with the candidate represented at prediction positions. | NodeEdgeBlock modulates its query-key interactions with edge features, updates edge features from these interactions, and conditions on a global stream. | Head-wise multiplicative/additive conditioning, symmetric endpoint interactions and an explicit edge residual/MLP at every layer. | Pre-norm, SiLU and scalar head logits are adaptations. There is no global stream. A cross-pair gradient test verifies nonlocal dependence. |
| Legacy graph backbone | — | — | E0 updates nodes using fixed edge channels. The shared nonlinear pair head already emits a scalar per pair before summation. | No recurrent edge representation existed across Transformer layers. E1 vs E0 changes the backbone while keeping aggregation and refinement. |
| Energy and mask | Bias-free readout per prediction position. | Symmetric edge classification output and padded-graph masks. | Bias-free shared readout after joint blocks. E1 sums all valid unordered pairs. E2/E3 sum unknown unordered pairs. | E2 compares the support of the energy sum, since E1 already has pair terms. The gradient is of the global sum, and self-verification ranks entire candidates. |
| State and refinement | Gaussian state; noise; softmax; ambient derivative; subtract update; optional RMSNorm. | No energy refinement. | Same order for E3, with smooth operations and fixed observed bonds. E5 uses logits as coordinate control. | The graph candidate is rebuilt at every call. Equivariance, padding, first/second derivatives and mixed derivatives are tested. |
| Local alpha | Per-position exponential with temperature 9, with detached scaling when earlier derivative graphs are truncated. | — | E3 uses the indexed pair energy with the same temperature and graph retention policy, and no exponent clamp. E0/E1/E2 keep the historic clamped graph scale. | The energy derivative remains global. A direct recurrence test checks the actual pair alpha and final normalization. Offsets change the exponential even if the global gradient is unchanged. |
| RMSNorm | Learnable scale initialized at one, default dtype epsilon, applied after the update including the final step in shipped S2. | LayerNorm in the graph Transformer. | Same PyTorch state normalizer on the five scores. D1/D3 disable it only for frozen diagnostic runs. | The dimensionality differs. The diagnostic separates rebasing, descent, normalization and realized displacement. |
| Landscape index | S2 requests one landscape. The sampled 2–4 updates repeat index zero. The time embedding is a learned prefix. | Diffusion time is external to this block comparison. | A stationary energy with no learned prefix. | Reuse of one landscape matches; omission of the learned constant conditioning remains a difference. |
| Training and replay | Final CE, truncated unrolling, replay concatenation, randomized steps/alpha, Langevin, AdamW and LR warm-up/cosine. | Denoising diffusion objective. | Final balanced CE (or B0 standard CE), inherited graph replay, Gaussian starts, AdamW and shared fixed LR during the architecture comparison. | Replay replaces matching graph contexts; validation normally uses three updates. Smoke traces verify actual activation and CPU resume equality. Scheduler remains available as a shared later factor. |
| Verification | Energy-based selection of predicted positions. | — | Whole-graph minimum energy versus confidence, random and oracle on identical proposal pools. | Also records logit RMS, Jensen–Shannon divergence, graph Hamming distance and duplicate fraction. Threshold and step selection stay in the calibration half. |

Pinned references:
[EBT paper](https://arxiv.org/html/2507.02092v1),
[EBT candidate projection/refinement and CE](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L33-L246),
[time prefix and scalar head](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/ar_ebt_time_embed.py#L701-L721),
[advanced inference and verification](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L380-L565),
[S2 launcher](https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/pretrain/ebt_s2.sh#L16-L60).
[DiGress paper](https://arxiv.org/abs/2209.14734),
[DiGress residual blocks](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/models/transformer_model.py#L60-L92),
[NodeEdgeBlock](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/models/transformer_model.py#L95-L213),
[edge symmetry and masking](https://github.com/cvignac/DiGress/blob/bdfa10cdedc9e274c755ac17dc42d633ea8f5909/src/models/transformer_model.py#L255-L284).

Observed shortest path, component membership, common neighbours,
atom-type pairs and endpoint-degree sum are independent opt-ins.
The primary pilots use none of these. Prediction-time RWPE supports
candidate, context, detached candidate and none. All primary experiments
use dynamic RWPE with K=8, Gaussian initial candidates and no predictor.

## Diagnostic interpretation

D0/D1/D2/D3 are interventions on the frozen B0/B2 checkpoints.
They leave trained weights fixed. Among D1–D3, D3 has the highest
B2 calibration AP at step 3 (.2068), below native D0 (.2211).
E4 therefore trains the D3 intervention from scratch. This selection
uses calibration AP and does not establish a general result about RMSNorm.
E5 changes the coordinate relative to E2 while keeping graph alpha.

The landscape CSV exports per-step means in the coordinate actually
updated. Optional compressed state files retain the masked logits,
gradients, effective alpha and final displacement at the report budgets.
The candidate probabilities, descent term and RMS correction can be
reconstructed from these and the checkpoint gain. No local Jacobian
spectral estimate was run. The use of a global energy means that pair
energies are not separately identifiable from the outer supervision.
