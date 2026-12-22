# Graph-EBT System 2 alignment audit

Pre-S2 graph commit `ae4ff65`. Official checkout `19420cbeae655bbf11930219a675ade6897019e8`.
The [paper, version 1](https://arxiv.org/html/2507.02092v1) provides the rationale
in §3.3, the OOD evaluation in §4.1.2, failure cases in Appendix B, training
settings in Appendix D, and pseudocode in Appendix I. The previous
[implementation audit](EBT_ALIGNMENT_AUDIT.md) follows the original launcher
and loss wrapper. The [pre-S2 results](PRE_S2_RESULTS.md) characterize
warm-start collapse on validation.

## Before the change

The original typed graph checkpoint used the reference graph energy, dynamic
RWPE, Gaussians, three logit steps with alpha 1, and masked final CE. The
warm-start study switched training initialization in one arm and held the
other arm Gaussian. Both retained the original dynamics. Alignment options
already existed in `dynamics.py` and `training.py`, including a short S2
smoke profile. The 50-epoch warm study did not activate random step size or
count, noise, replay, state RMSNorm, energy-dependent alpha, or truncation.
The separate normalized-coordinate warm pilot exercised the coordinate
change without combining it with the S2 recipe.

| Mechanism | Listing 1 | NLP S1 launcher | NLP S2 launcher | Original typed Graph-EBT | Aligned at pre-S2 |
|---|---|---|---|---|---|
| Candidate and CE | Noise, softmax inside the energy path, CE on raw updated scores | Adds softmax within the recurrence, normalized state passed to autograd, raw scores for CE | As S1, with RMSNorm on updated state | Gaussian five logits, CE on logits | Both coordinates available; warm study uses logits |
| Alpha | Fixed symbolic alpha | Learnable base 0.5 | Fixed base 0.5, token-level uniform factor 2, energy scaling | Fixed 1 | Options implemented; warm study fixed 1 |
| Updates | Fixed loop | Two landscapes | One learned landscape, actual 2–4 updates per train batch | Three, shared graph energy | Random range option; warm study fixed three |
| Replay and noise | Omitted | Off | FIFO augmentation and Gaussian pre-update noise | Off | Both options implemented, off in warm study |
| Outer differentiation | Pseudocode through selected updates | Default detach, mean step CE | No state detach, last inner gradient uses higher order, final CE | Full unrolling, final CE | Truncation available; warm study full unrolling |
| Energy representation | Energy conditioned on context and current prediction | Interleaved context and soft token embeddings including learned step token | Same, but token index is constant across the one landscape | Whole molecule, edge-biased Transformer and pair readout | Graph energy unchanged |

Official entry points are the [S1 launcher][s1], [S2 launcher][s2],
[`train_model.py` L147–151][entry] and [trainer dispatch L315–321][dispatch].
The flag for random counts in the S2 script is 3 with minimum 2. Because
the code uses an exclusive upper bound of flag + 2, the executed support
is 2, 3, 4; Table D.4 gives 2–3. The same table lists Langevin scale 5,
where the shipped script specifies 3. Routine NLP validation disables
random steps and base alpha sampling and uses the configured additive
noise. Advanced generation has separate step, alpha and noise controls.

Table 2 reports **percentage perplexity improvement** on OOD BigBench
Dyck Languages. It compares additional updates and additional updates
combined with self-verification. It concerns a language benchmark.

| Configuration | Thinking longer | With self-verification |
|---|---:|---:|
| Full | 7.19% | 18.7% |
| Without replay | 14.8% | 17.8% |
| Without Langevin | 17.2% | 17.0% |
| Without random step count | 0.00% | 9.65% |
| Without random step size | −1.47% | 0.19% |

Appendix B ties observed divergences to factors including training step
range and step size. Accordingly the graph evaluator retains discrete
reconstruction, CE and energy trajectories together, and tests longer
budgets separately from proposal selection.

## After the change

A0–A4 are cumulative and hold the backbone and masked final CE fixed.
A5 adds truncation, trainable RMSNorm and energy-conditioned alpha.
A6 switches to the normalized ambient coordinate with the same mechanisms.
The graph alpha scale stays at 1 for the common cohort. A0–A6 start fresh
unless `--fine-tune` is requested. Training corruption varies by epoch in
the primary comparison. The smokes fix corruption solely to guarantee
that replay can be exercised on a small training cohort.

| Mechanism | Paper | Official executed code | Graph implementation | Active in measured run | Verified | Residual |
|---|---|---|---|---|---|---|
| Random alpha | §3.3 | [Clamp, uniform and shape L77–86][alpha] | Once per trajectory per unknown unordered pair, shared across classes. Factor 2. | A6 CPU/MPS smoke base values 0.50022–1.99848. | Trace and seeded FP64 test. | Graph domain pair replaces token; base 1 replaces 0.5. |
| Random steps | Table D.4 | [Loop L93–113][count] | Inclusive 2–4, train-only, configurable. Fixed eval trajectory. | A6 CPU/MPS smoke 37 calls across 14 batches, with lengths 2, 3, 4. | Trace and explicit tests. | Diagnostic checkpoints include step 3 and use matched budgets through 32. |
| Langevin | §3.3 | [L118–143][noise] | Independent Gaussian noise on enabled unknown logits before softmax, std 3. Independent validation and inference switches. | A6 CPU/MPS train smoke noise per graph 26.60–43.30 in L2. | Seed, mask and nonzero trace. | A deterministic thinking-longer trajectory is the default evaluation artifact. |
| Replay | §3.3 | [Wrapper L190–200][wrapper], [FIFO L6–37][buffer] | Train-only exact-key Bernoulli substitution, key includes ID, node order/features, context and unknown mask. Detached final raw scores are the only values stored. | A6 CPU/MPS smoke 26 hits from 52 eligible draws across 102 graph visits. A6 two-epoch CPU pilot 117 hits / 16,000 graph visits (0.731%). | Context mismatch rejection and replay checkpoint round trip. | Intentional graph adaptation. NLP appends random old sequences, whereas fixed graph batch size uses compatible substitution. Capacity 32,768 bounds two-epoch context coverage. Sparse replay remains a material limitation. |
| Backpropagation | Appendix I | [L118–153][noise] | Early gradients use no higher order, carried state stays connected. Last inner gradient differentiates through the energy. | 14 higher-order updates in each smoke, one per batch. | Both coordinates receive finite nonzero energy gradients in FP64 tests. | Same truncation logic. |
| Outer CE | Listing 1 | [L209–246][loss] | Masked CE solely on final raw scores and unknown unordered pairs. Target is consumed after refinement and replay insertion. | Finite train and validation CE in both smoke runs. | Original regressions and unrolled tests. | Necessary per-pair graph adaptation. |
| Coordinate and graph constraints | Listing 1 uses logits | [L126–153][noise] rebinds prediction to softmax before grad | A5 differentiates through softmax. A6 subtracts the ambient probability gradient from softmax values and treats result as raw scores. Each energy call sees renormalized nonnegative probabilities; observed bonds remain fixed. | A6 recurrence tested and used in both smoke runs. | FP64 finite differences and double backward through RWPE, exact A0 and post-softmax recurrence tests. | Molecule masking and RWPE input checks are necessary graph adaptations. |
| State and energy scale | Details in D/I | [L164–185][state] | RMSNorm on the five scores. Alpha uses exp of energy per valid pair divided by 9, with bounded exponent. | A6 actual selected configuration and effective alpha traces. | Runtime and checkpoint config; base and effective alpha recorded separately. | Graph sum readout has a different scale and gradient geometry. No optimizer change in main ablations. |
| Step embedding | §3.3 landscape sharing | [S2 launcher][s2], [time embedding L701–721][time] | Stationary energy shared by all steps and no extra token. | Evaluated through step 32. | Runtime trajectory. | Intentional architectural difference. The official learned token is held at index 0 under the one-landscape recipe. The graph backbone is kept fixed. |
| Optimizer | Table D.4 | [Trainer L336–379][opt] and [S2 launcher][s2] | Existing AdamW and clip 1, optional warmup and cosine floor at 10%; main pilot retains original fixed LR. | AdamW and clip used in pilots. | Runtime trainer config; scheduler optional. | NLP LR, weight decay, warmup and budget are domain-specific. |
| Self-verification | §4.1.2, Appendix I | [L395–435][select], [L535–564][infer] | Score whole normalized graph proposals. All selectors see fixed prefix pools, for 1, 2, 4, 8, 16 independent Gaussian starts. Direct-predictor hard proposals use the shared legacy pool. | Verified using CPU pools. | Budget-one selectors match and candidate ordering is checked for direct pools. | Whole-molecule choice instead of per-token choice. |
| Resume and provenance | — | — | Lightning optimizer/scheduler checkpoints plus CPU refinement RNG and replay serialization. Epoch seed schedules data order on S2. | Checkpoint state saved in both smoke runs. | CPU restart from epoch 0 exactly reproduced epoch 1 traces, weights, RNG and optimizer-group settings with the scheduler enabled. | Mid-epoch replay is unsupported. Changing planned cosine budget on resume is rejected. |

For end-to-end provenance see `config.json`, `run.json`,
`training_cost.json`, Lightning metrics and `trace.jsonl` in
`artifacts/ebt-s2-alignment/`. These runs were produced in a worktree
before the implementation commit; the source digest in each manifest
records the actual code. The optional target-based oracle is a separate
diagnostic trajectory and does not participate in selection.

[s1]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/pretrain/ebt_s1.sh#L16-L43
[s2]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/job_scripts/nlp/pretrain/ebt_s2.sh#L16-L60
[entry]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/train_model.py#L147-L151
[dispatch]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/base_model_trainer.py#L315-L321
[alpha]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L77-L86
[count]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L93-L113
[noise]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L118-L153
[state]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L164-L185
[wrapper]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L190-L200
[buffer]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/replay_buffer.py#L6-L37
[loss]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L209-L246
[time]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/ar_ebt_time_embed.py#L701-L721
[opt]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/base_model_trainer.py#L336-L379
[select]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L395-L435
[infer]: https://github.com/alexiglad/EBT/blob/19420cbeae655bbf11930219a675ade6897019e8/model/nlp/ebt.py#L535-L564
