# Does the entropy gate spend its extra reader context on the right questions?

The gate sends all ten paragraphs when Jev selection entropy exceeds the median from development. Otherwise it sends the Jev maximum-probability five. The random policy widens the same number of questions per cohort and dataset, drawn uniformly without replacement. Its expected score is available exactly when both potential reader answers are observed on each question.

| Cohort | Dataset | Widened | Gate F1 | Random expected F1 | Gate minus random, points (95% CI) | Gate / random mean prompt tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| confirmation | musique | 20/60 | 12.95% | 12.63% | +0.32 (-0.93, +1.60) | 941.4 / 953.5 |
| confirmation | qasper | 36/60 | 32.23% | 31.31% | +0.91 (-2.08, +4.10) | 1124.3 / 1088.4 |

The paired 95% intervals use 10,000 cluster-bootstrap draws grouped by MuSiQue question component or QASPER paper. Each resample matches its own gate widening rate. Matching the count of ten-paragraph prompts allows variation in their token lengths. The JSON also records the central 95% of scores across 50,000 randomized assignments on the fixed questions. This range describes allocation variability.

[Metrics and randomization results](gate.json)
