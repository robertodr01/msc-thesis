# Balanced cross-entropy, 10 epochs

Seed 42, QM9, 8,000 training molecules and 1,000 validation molecules.
B0 and B2 start from matched Gaussian candidates. Both were trained
from scratch on MPS FP32 for 2,500 optimizer steps. Results use the last
checkpoint and deterministic refinement. Sources are
`artifacts/ebt-sparse-alignment/mac-10ep-B{0,2}` and
`artifacts/ebt-sparse-alignment/mac-10ep-diagnose-B{0,2}`.

| Validation, step 3 | B0 | B2 |
|---|---:|---:|
| Average precision | .13425 | .19827 |
| MRR | .37610 | .46188 |
| Oracle recall at true missing-bond count | .16700 | .23283 |
| Errors at the common cutoff | 1.956 | 22.814 |
| F1 at maximum-F1 cutoff | .20163 | .27192 |
| Errors at maximum-F1 cutoff | 4.686 | 4.003 |
| Typed exact matches at maximum-F1 cutoff | 1 | 6 |

The maximum-F1 cutoff was fit and evaluated on the same validation
molecules. These values motivate an independent calibration comparison.
The no-bond rule gives 1.956 errors per graph. At step 32, B2 has AP .19820
and 22.853 errors at the common cutoff. The oracle uses the true number of
missing bonds for diagnosis only.
