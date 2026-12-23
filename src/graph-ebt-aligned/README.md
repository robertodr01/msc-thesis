# Graph-EBT alignment audit and experimental pipeline

## Percorso per la tesi

- [Review della codebase](CODEBASE_REVIEW.md) e
  [audit di allineamento S2](EBT_S2_ALIGNMENT_AUDIT.md).
- [Calibrazione separata](HELDOUT_CALIBRATION.md) e
  [continuazione B0/B2 fino a 50 epoche](BALANCED_EXTENSION.md).
- [Notebook di analisi](notebooks/ebt_sparse_analysis.ipynb).
- [Pilota di allineamento storico](RESULTS.md). In quel pilota A1 indica
  la coordinata post-softmax. Con --s2, A1 indica la randomizzazione
  dello step size e A6 usa la coordinata post-softmax con il profilo completo.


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

## Does warm-start refinement collapse?

Both arms start from the same pretrained typed dynamic EBT checkpoint by default
(`--start-from original`). The earlier one-epoch warm pilot trained from seeded
random weights. For a replication extended from that same epoch-zero
initialization, use `--start-from pilot-seed` for both arms. One arm always
starts its training refinement from the frozen direct proposer, the other from
Gaussian logits. Both use the same three unrolled logit steps, alpha, masked CE,
optimizer and training corruption sequence. The candidate itself, RWPE and
the optimizer receive no new loss or constraints.

```bash
EBT=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
DIRECT=artifacts/rwpe-warm-start-s42/checkpoints/epoch=47-step=12000.ckpt
CUTOFF=-0.8816981315612793

caffeinate -i uv run --locked python -m graph_ebt_aligned.collapse \
  --ebt "$EBT" --direct "$DIRECT" --cutoff "$CUTOFF" \
  --start-from original --arm both --epochs 50 --accelerator mps \
  --output artifacts/ebt-alignment/collapse-s42
```

This launches the two FP32 runs sequentially with Lightning progress bars.
Each run saves a full Lightning checkpoint and validation CSVs at epochs
0, 1, 5, 10, 20, 30 and 50. Use a fresh output directory for each invocation.
The two arms can also be launched separately using `--arm warm` and
`--arm gaussian` with different output directories. For a CPU wiring check,
add `--smoke --accelerator cpu` and choose a different output path.

At every milestone both checkpoints are evaluated with both initializations.
The primary comparison uses a common warm start. Its step zero is the
frozen direct reference, while epoch zero is the energy model before
fine-tuning. The Gaussian evaluation checks the behavior learned under the
control's own training initialization. The `reference/` directory scores the
untouched pretrained EBT and an oracle CE update, separately from the training
arms, on both initializations. The oracle uses the labels only in this
explicitly marked diagnostic and averages CE over unknown pairs per molecule.

`*_summary.csv` contains aggregate reconstruction metrics, masked CE, initial
and final energies, graph win/tie/loss counts, and the number of cases where
errors rise despite lower energy. `*_graphs.csv` retains per-molecule values,
including KL(p₀‖pₜ), raw logit drift, energetic-gradient and outgoing-update
norms, cosine with the CE gradient, and corrected/ruined/changed counts from
step zero and from the previous step. There is a gradient evaluation at
step 3 but no outgoing update. In `*_strata.csv`, confidence is the maximum
class probability of the frozen direct proposer (below 0.6, 0.6–0.9, or at
least 0.9). Initial correctness is based on the step-zero decode of the
trajectory being measured. Pair norms, KL, CE and corrections are averaged
within each correctness/confidence stratum, with denominators recorded.

The last section of the analysis notebook reads the completed milestones as
they become available. Smaller updates with little probability drift and few
changed pairs support the preservation hypothesis. Judge a correction benefit
by the paired error and exact-match gains over the proposer, and compare the
magnitudes to the original energy checkpoint on the very same initial logits.
No test loader is used by this command.

## Pilota System 2 su Mac

L'opzione `--s2` seleziona la nuova griglia cumulativa mantenendo il significato
dei profili precedenti senza l'opzione. L'[audit](EBT_S2_ALIGNMENT_AUDIT.md)
documenta il confronto con l'implementazione NLP. Il
[notebook](notebooks/ebt_s2_alignment_analysis.ipynb) legge gli artefatti salvati
e genera PDF sotto `artifacts/ebt-s2-alignment/figures/`.

```bash
EBT=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
DIRECT=artifacts/rwpe-warm-start-s42/checkpoints/epoch=47-step=12000.ckpt
OUT=artifacts/ebt-s2-alignment
CUTOFF=-0.8816981315612793

# Smoke FP32 con due epoche e corruzione di training fissa.
caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 \
  --accelerator mps --smoke --ebt "$EBT" --cutoff "$CUTOFF" --output "$OUT/mac-smoke"

# Pilota principale, due epoche su 10.000 molecole, seed 42.
for profile in A0 A1 A2 A3 A4 A5 A6; do
  caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile "$profile" \
    --accelerator mps --seed 42 --epochs 2 --ebt "$EBT" --cutoff "$CUTOFF" \
    --output "$OUT/mac-pilot-$profile" || break
done

# Valutazione stocastica e controllo oracle CE separato.
caffeinate -i uv run --locked graph-ebt-aligned evaluate --s2 --stochastic --oracle-ce \
  --accelerator mps --ebt "$EBT" --aligned "$OUT/mac-pilot-A6/selected.ckpt" \
  --cutoff "$CUTOFF" --output "$OUT/mac-A6-stochastic"

# Self-verification gaussiana con pool 1/2/4/8/16. Per A0 cambiare checkpoint e output.
caffeinate -i uv run --locked graph-ebt-aligned verify --s2 --accelerator mps \
  --ebt "$EBT" --aligned "$OUT/mac-pilot-A6/selected.ckpt" --cutoff "$CUTOFF" \
  --output "$OUT/mac-A6-gaussian-verify"

# Reranking del pool comune prodotto dal predittore diretto congelato.
caffeinate -i uv run --locked graph-ebt-aligned verify --s2 --accelerator mps \
  --ebt "$EBT" --direct "$DIRECT" --aligned "$OUT/mac-pilot-A6/selected.ckpt" \
  --control-aligned "$OUT/mac-pilot-A0/selected.ckpt" --cutoff "$CUTOFF" \
  --output "$OUT/mac-A6-direct-verify"

# Diagnostica warm-start con backbone iniziale identico nel confronto di fine-tuning.
caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A5 \
  --fine-tune --set '{"initial":"warm"}' --direct "$DIRECT" --ebt "$EBT" \
  --accelerator mps --epochs 2 --cutoff "$CUTOFF" --output "$OUT/mac-A5-warm"

# Ripresa da ultimo checkpoint di fine epoca dopo un'interruzione.
caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 \
  --accelerator mps --seed 42 --epochs 2 --ebt "$EBT" --cutoff "$CUTOFF" \
  --resume "$OUT/mac-pilot-A6/checkpoints/last.ckpt" --output "$OUT/mac-pilot-A6"

uv run --locked ruff check src/graph-ebt-aligned
uv run --locked pytest -q
```

Per confrontare il fine-tuning gaussiano a parità di punto di partenza, usare
`--fine-tune` per tutti i profili e una directory dedicata. L'opzione
`--warmup-steps N` attiva il warmup lineare e cosine decay fino al 10% del LR.
Usare lo stesso budget pianificato e la stessa configurazione alla ripresa.
Il confronto primario mantiene il LR fisso dei grafi. La validazione di
training per A3–A6 usa il rumore configurato. La traiettoria post-training
salvata dal comando `train` è deterministica salvo `--stochastic`. I candidati
iniziali delle traiettorie sono appaiati per seed e molecola. I checkpoint e
il log della corruzione, delle probabilità e delle metriche rimangono
separati dagli studi warm-start precedenti.

## Diagnosi dei grafi sparsi

Il [report](SPARSE_GRAPH_DIAGNOSTICS.md) descrive i checkpoint congelati, le
loss, il protocollo di overfitting e le ablation. Il
[notebook](notebooks/ebt_sparse_analysis.ipynb) legge gli artefatti salvati.

```bash
EBT=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
DIRECT=artifacts/rwpe-warm-start-s42/checkpoints/epoch=47-step=12000.ckpt
S2=artifacts/ebt-s2-alignment
OUT=artifacts/ebt-sparse-alignment
CUTOFF=-0.8816981315612793

for profile in A0 A1 A5 A6; do
  caffeinate -i uv run --locked python -m graph_ebt_aligned.sparse --accelerator mps \
    --ebt "$EBT" --aligned "$S2/cpu-final-$profile/selected.ckpt" --oracles \
    --output "$OUT/mac-diagnose-$profile" || break
done
caffeinate -i uv run --locked python -m graph_ebt_aligned.sparse --accelerator mps \
  --ebt "$EBT" --direct "$DIRECT" --output "$OUT/mac-diagnose-controls"

for flag in rmsnorm energy-scale; do
  caffeinate -i uv run --locked python -m graph_ebt_aligned.sparse --accelerator mps \
    --ebt "$EBT" --aligned "$S2/cpu-final-A6/selected.ckpt" \
    "--disable-$flag" --output "$OUT/mac-A6-no-$flag" || break
done

caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 --sparse-arm B5 \
  --accelerator mps --smoke --ebt "$EBT" --cutoff "$CUTOFF" --output "$OUT/mac-smoke"

for profile in A0 A5 A6; do
  for count in 1 32 64; do
    caffeinate -i uv run --locked graph-ebt-aligned overfit --s2 --profile "$profile" \
      --accelerator mps --overfit-graphs "$count" --iterations 100 --ebt "$EBT" \
      --cutoff "$CUTOFF" --output "$OUT/mac-overfit-$profile-$count" || break
  done
done

for arm in B0 B1 B2 B3 B4 B5; do
  caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 --sparse-arm "$arm" \
    --accelerator mps --epochs 2 --ebt "$EBT" --cutoff "$CUTOFF" \
    --output "$OUT/mac-pilot-$arm" || break
done
for weight in 0.25 0.75; do
  caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 --sparse-arm B3 \
    --positive-weight "$weight" --accelerator mps --epochs 2 --ebt "$EBT" \
    --cutoff "$CUTOFF" --output "$OUT/mac-B3-weight-$weight" || break
done
for arm in R0 R1 R2 R3; do
  caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 --replay-arm "$arm" \
    --accelerator mps --epochs 2 --ebt "$EBT" --cutoff "$CUTOFF" \
    --output "$OUT/mac-pilot-$arm" || break
done

# Esempio di self-verification con la soglia comune e il prior del checkpoint.
caffeinate -i uv run --locked graph-ebt-aligned verify --s2 --accelerator mps \
  --ebt "$EBT" --aligned "$OUT/mac-pilot-B3/checkpoints/last.ckpt" \
  --cutoff "$CUTOFF" --output "$OUT/mac-B3-verify"
```

Per l'analisi dei piloti, passare ogni `checkpoints/last.ckpt` al comando
`python -m graph_ebt_aligned.sparse` con un nuovo `--output`. L'ultimo
checkpoint mantiene fisso il numero di aggiornamenti fra B0–B5 e R0–R3.
Il checkpoint selezionato per CE di validation è salvato a parte. A5
rimane disponibile passando `--profile A5`. Il peso positivo è 0,5 e il
peso del tipo 1.0 salvo `--positive-weight` e `--type-weight`.
La modalità `--oracles` salva due controlli con target in sottocartelle
dedicate. Le soglie fit sulla validation restano esplorative.

## Calibrazione su una metà separata della validation

Il [report](HELDOUT_CALIBRATION.md) documenta soglie, budget, confronto con
il predittore diretto e limiti della separazione 500/500. Il comando
ricalcola gli score dai checkpoint congelati, con progress bar, senza
avviare training o valutare il test set.

```bash
EBT=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
DIRECT=artifacts/rwpe-warm-start-s42/checkpoints/epoch=47-step=12000.ckpt
SPARSE=artifacts/ebt-sparse-alignment

uv run --locked python -m graph_ebt_aligned.heldout \
  --ebt "$EBT" --direct "$DIRECT" \
  --b0 "$SPARSE/mac-10ep-B0/checkpoints/last.ckpt" \
  --b2 "$SPARSE/mac-10ep-B2/checkpoints/last.ckpt" \
  --accelerator cpu --seed 42 --split-seed 20261222 --bootstrap 5000 \
  --output artifacts/ebt-sparse-heldout-calibration/reproduction

uv run --locked ruff check src/graph-ebt-aligned
uv run --locked pytest -q
```

## Continuazione bilanciata da 10 a 50 epoche

Il [report](BALANCED_EXTENSION.md) riporta i controlli sulla ripresa
e i risultati. Le estensioni partono dai checkpoint originali di fine
epoca 10 e scrivono in nuove directory. Lightning mostra la progress
bar. L'opzione `--epochs` è il totale e non il numero di epoche da aggiungere.

```bash
EBT=artifacts/rwpe-typed-full/candidate-k8-s42-eb25bf4b1bd8e29d/selected.ckpt
DIRECT=artifacts/rwpe-warm-start-s42/checkpoints/epoch=47-step=12000.ckpt
OLD=artifacts/ebt-sparse-alignment
OUT=artifacts/ebt-balanced-extended-reproduction
SPLIT=artifacts/ebt-sparse-heldout-calibration/seed-20261222/split.csv

for arm in B0 B2; do
  caffeinate -i uv run --locked graph-ebt-aligned train --s2 --profile A6 \
    --sparse-arm "$arm" --accelerator mps --seed 42 --epochs 50 \
    --ebt "$EBT" --cutoff -0.8816981315612793 \
    --resume "$OLD/mac-10ep-$arm/checkpoints/last.ckpt" --output "$OUT/$arm" || break
done

for epoch in 10 15 20 30 40 50; do
  if [ "$epoch" -eq 10 ]; then
    B0="$OLD/mac-10ep-B0/checkpoints/last.ckpt"
    B2="$OLD/mac-10ep-B2/checkpoints/last.ckpt"
  else
    tag="epoch=$((epoch - 1))-step=$((epoch * 250)).ckpt"
    B0="$OUT/B0/checkpoints/$tag"
    B2="$OUT/B2/checkpoints/$tag"
  fi
  caffeinate -i uv run --locked python -m graph_ebt_aligned.heldout \
    --ebt "$EBT" --direct "$DIRECT" --b0 "$B0" --b2 "$B2" \
    --accelerator cpu --reference-split "$SPLIT" --landscape \
    --output "$OUT/evaluation/epoch-$epoch" || break
done

caffeinate -i uv run --locked python -m graph_ebt_aligned.extended \
  --ebt "$EBT" --root "$OUT" --analysis "$OUT/evaluation" --earlier "$OLD" \
  --split "$SPLIT" --output "$OUT/summary"

uv run --locked ruff check src/graph-ebt-aligned
uv run --locked pytest -q
```

Lo smoke CPU di ripresa si può riprodurre dal checkpoint B5 di fine
prima epoca. Il confronto è con lo smoke CPU ininterrotto di due epoche.

```bash
uv run --locked graph-ebt-aligned train --s2 --profile A6 --sparse-arm B5 \
  --accelerator cpu --smoke --ebt "$EBT" --cutoff -0.8816981315612793 \
  --resume "$OLD/smoke-cpu/checkpoints/epoch=0-step=7.ckpt" \
  --output "$OUT/resume-smoke-cpu"
```
