# Graph-EBT alignment audit and experimental pipeline

Read [EBT_ALIGNMENT_AUDIT.md](EBT_ALIGNMENT_AUDIT.md) before interpreting the profiles. The module uses the existing typed Graph Transformer, packed unknown pairs, corruption and splits. It writes only to the specified output folder. The original CLI and checkpoints are independent.

## Coordinates and profiles

- **A0** ordinary logit-gradient refinement, fixed alpha 1, three steps, final CE.
- **A1** upstream update coordinate only. At each step compute p = softmax(z), differentiate energy with respect to p, and carry the raw state p − alpha × grad(p). At the next step reapply softmax. CE sees the raw post-update state.
- **A2** fixed alpha 0.5 only. Use `--set '{"alpha":1,"alpha_factor":2}'` to separately ablate alpha randomization, or `--set '{"learn_alpha":true}'` to train the step size. The latter uses a separate optimizer group with no weight decay. The factor samples one coefficient per packed pair per forward.
- **A3** randomize 2–3 training steps. Evaluates with three by default.
- **A4** train-only exact-context replay with probability 0.5 on a hit. It substitutes a detached candidate within the fresh batch. The FIFO stores neither target nor validation examples.
- **A5** train with pre-normalization Gaussian noise std 3 and evaluate deterministically. Eval noise and first-step-only noise are separate controls.
- **A6** Graph-EBT adaptation of the pinned public NLP S2 shell script. Post-softmax updates, fixed base alpha 0.5 with random factor 2, 2–4 training steps, 4 validation steps, last-step Hessian and final CE, RMSNorm of the raw state, replay, and std 3 noise. For graphwise alpha modulation, divide total energy by valid pairs and evaluate the bounded exponential at temperature 9.
- **A7** A6 with a training-only marginal-aware prior. Compare A7 against A6 to isolate the prior. To isolate the prior against A0 use `--profile A0 --set '{"initial":"marginal"}'`.

Dynamics fields can be set independently with `--set`. For example `{"detach_state":true,"supervision":"mean"}` reproduces the S1 differentiation and supervision choices while keeping the chosen graph setup. `{"initial":"warm"}` requires a matching-seed frozen proposer. Fit and freeze a separate proposer per seed for warm-start confirmation. The official and Gaussian initializations are aliases at std 1. Marginals use the masked training pairs at epoch zero with add-one smoothing. `train` and `overfit` initialize an identical backbone by seed for each profile. The reference checkpoint gives the architecture and refinement settings. `sweep` uses its actual frozen weights.

## Commands on macOS

Run from the root of the repository. The command lines below use the seed-42 checkpoint paths from the completed typed and warm-start runs.

```bash
EBT=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
DIRECT=artifacts/rwpe-warm-start-s42/checkpoints/epoch=47-step=12000.ckpt
CUTOFF=-0.8816981315612793

uv run --locked ruff check src/graph-ebt-aligned
uv run --locked pytest -q

# Smoke test of the combined training and evaluation path
caffeinate -i uv run --locked graph-ebt-aligned train \
  --ebt "$EBT" --direct "$DIRECT" --profile A6 --accelerator cpu --smoke \
  --output artifacts/ebt-alignment/smoke-cpu
# Change to --accelerator mps and use a separate output directory for the Metal smoke.

# Frozen validation sweep. Includes all nine alpha values, both coordinates and the CE oracle.
caffeinate -i uv run --locked graph-ebt-aligned sweep \
  --ebt "$EBT" --direct "$DIRECT" --cutoff "$CUTOFF" --accelerator mps \
  --initializations gaussian warm marginal --output artifacts/ebt-alignment/frozen-mps

# Fixed 40-molecule training set with one corruption and common initial logits.
for profile in A0 A1; do
  caffeinate -i uv run --locked graph-ebt-aligned overfit \
    --ebt "$EBT" --direct "$DIRECT" --accelerator cpu --profile "$profile" \
    --iterations 700 --output "artifacts/ebt-alignment/overfit-width64-${profile}"
done

# Equal-budget validation pilots. Omit profiles without a scientific justification.
for profile in A0 A1 A2 A3 A4 A5 A6 A7; do
  caffeinate -i uv run --locked graph-ebt-aligned train \
    --ebt "$EBT" --direct "$DIRECT" --cutoff "$CUTOFF" --accelerator mps \
    --seed 42 --profile "$profile" --epochs 3 --output "artifacts/ebt-alignment/pilot-${profile}"
done

# Evaluate deterministic vs. noisy updates on one fitted checkpoint.
caffeinate -i uv run --locked graph-ebt-aligned evaluate \
  --ebt "$EBT" --direct "$DIRECT" --cutoff "$CUTOFF" --accelerator mps \
  --aligned artifacts/ebt-alignment/pilot-A5/selected.ckpt --set '{"noise_eval":3}' \
  --output artifacts/ebt-alignment/pilot-A5-noisy

# Shared-pool self-verification after training. Use --split test only once
# the configuration is frozen, and score all three seeds separately.
caffeinate -i uv run --locked graph-ebt-aligned verify \
  --ebt "$EBT" --direct "$DIRECT" --cutoff "$CUTOFF" --accelerator mps \
  --aligned artifacts/ebt-alignment/pilot-A6/selected.ckpt \
  --output artifacts/ebt-alignment/verify-A6
```

For confirmation, pass the chosen profile and the predeclared epoch budget to
`train --seed 42`, `--seed 43`, and `--seed 44` with separate output folders.
Use `evaluate --aligned ... --split test` afterwards. Supply the matching seed's
Gaussian EBT reference and direct proposer when comparing or verifying.

## Reading the files

- `config.json` and `run.json` record commit IDs, a digest of local sources, input checkpoint SHA-256, device settings and the effective parameters or overrides.
- `trajectory.csv` contains aggregate reconstruction and gradient metrics. The frozen sweep uses `graphs.csv.gz` for the per-molecule rows. Pilot trajectories use `graphs.csv`.
- At a recorded budget the update fields describe the next update, if any. Changes compare consecutive recorded budgets, so 4→8 is a four-update interval. With noise, energy is evaluated on the unperturbed candidate and gradients refer to the perturbed point at which the update was calculated.
- The ambient gradient norm and logit gradient norm refer to the same energy evaluation. The high-confidence ratio groups unknown pairs by whether their maximum probability is at least 0.9. The cosine of the applied direction compares the negative realized update with the CE gradient at the current raw logits.
- `overfit.csv` includes pair accuracy, recall on masked true bonds, whole-graph exact match and the all-absent accuracy baseline. This is diagnostic training-set fit.
- `verification.csv` compares probability and both energy selectors on the same eight proposals, plus the oracle. The oracle uses the labels only to score the available options. All energies score the same +4/−4 encoding for a given candidate.
- `notebooks/ebt_alignment_analysis.ipynb` reads these files and reports missing experiments explicitly. The CE oracle is a diagnostic in the frozen sweep and should never participate in inference or validation model selection.
