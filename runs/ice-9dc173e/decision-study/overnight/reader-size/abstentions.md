# Where did the reader's F1 difference come from?

This descriptive breakdown partitions all 60 questions in each dataset by the scorer's abstention flag for each answer. Malformed JSON is scored according to the archived parser. A contribution is the sum of the paired F1 changes within one group, divided by all 60 questions. The contributions add to the overall difference. These groups are defined after the reader answers and do not establish a causal mediation effect.

| Dataset | Reader | Answer status | Questions | Contribution to full-sample F1 difference (points) | Exact answers, Jev / BGE |
|---|---|---|---:|---:|---:|
| musique | 3B | Both abstained | 22 | +0.00 | 0 / 0 |
| musique | 3B | Both answered | 13 | +1.34 | 0 / 0 |
| musique | 3B | Only BGE context answered | 9 | -1.09 | 0 / 0 |
| musique | 3B | Only Jev context answered | 16 | +6.58 | 2 / 0 |
| musique | 1.5B | Both abstained | 2 | +0.00 | 0 / 0 |
| musique | 1.5B | Both answered | 49 | +7.49 | 11 / 8 |
| musique | 1.5B | Only BGE context answered | 4 | -3.19 | 0 / 1 |
| musique | 1.5B | Only Jev context answered | 5 | +2.79 | 1 / 0 |
| qasper | 3B | Both abstained | 19 | +0.00 | 0 / 0 |
| qasper | 3B | Both answered | 19 | -1.75 | 2 / 3 |
| qasper | 3B | Only BGE context answered | 10 | -3.32 | 0 / 0 |
| qasper | 3B | Only Jev context answered | 12 | +5.24 | 1 / 0 |
| qasper | 1.5B | Both abstained | 1 | +0.00 | 0 / 0 |
| qasper | 1.5B | Both answered | 58 | +0.03 | 7 / 7 |
| qasper | 1.5B | Only BGE context answered | 1 | -0.09 | 0 / 0 |

## Sensitivity to one question family or paper

Each range drops one original question family or paper at a time and recomputes the mean paired F1 difference on all other questions. It is a range across omissions, not a confidence interval.

| Dataset | Reader | Groups | Lowest remaining difference | Highest remaining difference |
|---|---|---:|---:|---:|
| musique | 3B | 48 | +5.35 | +7.63 |
| musique | 1.5B | 48 | +5.37 | +9.06 |
| qasper | 3B | 51 | -1.52 | +1.55 |
| qasper | 1.5B | 51 | -0.68 | +0.32 |
