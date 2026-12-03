# Cluster-level paired sign-flip sensitivity check

This post hoc check flips the sign of all within-question differences together for each MuSiQue family or QASPER paper. It tests the null that the joint distribution of group differences is symmetric under those independent sign flips. It is an observational sensitivity analysis. Holm correction covers these eight comparisons only.

| Dataset | Cohort | Comparator | Jev gain in questions | Clusters with a nonzero net difference | Two-sided p | Holm-adjusted p |
|---|---|---|---:|---:|---:|---:|
| musique | dev | rerank | +18 | 17 | 1.526e-05 | 0.0001221 |
| qasper | dev | rerank | +1 | 1 | 1 | 1 |
| musique | confirmation | rerank | +15 | 13 | 0.0002441 | 0.001709 |
| qasper | confirmation | rerank | +4 | 6 | 0.2188 | 0.875 |
| musique | dev | bge | +6 | 6 | 0.03125 | 0.1562 |
| qasper | dev | bge | +3 | 3 | 0.25 | 0.875 |
| musique | confirmation | bge | +10 | 8 | 0.007812 | 0.04688 |
| qasper | confirmation | bge | +4 | 6 | 0.2188 | 0.875 |
