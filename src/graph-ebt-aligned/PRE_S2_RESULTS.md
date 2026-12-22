# Warm-start refinement before System 2

Seed 42, validation only, 1,000 molecules. All rows use the frozen direct
predictor's proposal at evaluation. Gaussian describes the training initialization.
The two fine-tuning arms start at the same original checkpoint and run for 50 epochs.

| Model and steps | Errors / graph | MRR | CE | Typed exact matches |
|---|---:|---:|---:|---:|
| Direct, 0 | 2.141 | .544 | .2141 | 19 |
| Original EBT, 3 | 2.845 | .371 | .3119 | 4 |
| Gaussian fine-tuning, 3 | 2.578 | .422 | .3040 | 10 |
| Warm fine-tuning, 1 | 2.120 | .558 | .2106 | 14 |
| Warm fine-tuning, 3 | 2.211 | .563 | .2091 | 19 |
| Diagnostic CE oracle, 3 | 1.994 | .703 | .2011 | 32 |

The mean first update norm drops from 3.56 to 0.435, and initial-to-final KL
from 0.105 to 0.0063. At three steps, warm fine-tuning improves 166 molecules,
leaves 616 unchanged, and worsens 218, while energy falls for all 1,000.
It corrects 356 pairs and spoils 426. Among 546 initially wrong pairs with
confidence at least 0.9, just three are corrected. The oracle uses the labels
for a diagnostic gradient and is excluded from real inference.

Source: `artifacts/ebt-alignment/collapse-s42/`. Checkpoints and raw diagnostics
remain in ignored artifact directories.
