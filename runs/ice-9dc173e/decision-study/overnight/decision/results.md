# Can Jev's subset distribution improve evidence selection?

On the 120 confirmation questions, switching from the most probable set of five paragraphs to the five paragraphs with the largest inclusion probabilities changed 56 sets. Both rules covered a complete annotated evidence set on 70 questions. Widening high-entropy questions to ten paragraphs recovered one additional complete set. Widening the same number of questions at random within each dataset would recover 1.27 on average.

## Evidence recovered

Each row covers 60 questions. Complete means the context contains every paragraph in at least one annotated gold set. Recall is the mean fraction recovered in the best-covered gold set for each question. The random routing column gives the expected number with complete evidence when widening exactly as many questions as the entropy rule.

| Cohort | Dataset | First five complete | MAP five complete | Marginal five complete | Entropy gate complete | Random routing complete | All ten complete | Questions widened |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | MuSiQue | 11 | 28 | 30 | 31 | 29.60 | 32 | 24 |
| Development | QASPER | 26 | 33 | 33 | 34 | 33.60 | 34 | 36 |
| Confirmation | MuSiQue | 18 | 34 | 34 | 34 | 34.67 | 36 | 20 |
| Confirmation | QASPER | 23 | 36 | 36 | 37 | 36.60 | 37 | 36 |

| Cohort | Dataset | MAP recall | Marginal recall | Marginal minus MAP, pp (95% interval) | Entropy gate recall | Random routing recall | All ten recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development | MuSiQue | 77.78% | 79.72% | +1.94 (+0.41 to +3.91) | 79.72% | 78.89% | 80.56% |
| Development | QASPER | 60.81% | 60.81% | 0.00 (0.00 to 0.00) | 62.47% | 61.81% | 62.47% |
| Confirmation | MuSiQue | 81.39% | 82.36% | +0.97 (-0.74 to +2.92) | 83.61% | 82.41% | 84.44% |
| Confirmation | QASPER | 65.38% | 66.21% | +0.83 (0.00 to +2.63) | 67.04% | 66.38% | 67.04% |

MuSiQue had one marginal-only and one MAP-only complete set on confirmation. Their paired difference was 0.00 percentage points (95% cluster interval -5.00 to +5.00). Every QASPER confirmation question had the same complete-evidence outcome under both rules. Its zero-width empirical interval reflects identical observed outcomes.

Only three confirmation questions had complete evidence in ten paragraphs and incomplete evidence in MAP five. The entropy rule widened 56 questions, bringing the mean from 5 to 7.33 paragraphs. It missed both rescuable MuSiQue questions and caught the single rescuable QASPER question. At the same paragraph count, the gate's complete-evidence difference versus random widening was -1.11 percentage points on MuSiQue (95% interval -2.96 to 0.00) and +0.67 on QASPER (0.00 to +2.23). Neither reached the prespecified positive lower bound. Reader answer accuracy and prompt-token cost require their own measurements.

## Freeze and verification

All 240 archived requests include probabilities for all 252 five-of-ten choices. Each row sums to exactly one at the reported precision of 0.01. All 240 provider choices attained the maximum reported probability. The reported values can hide distinctions below that precision. The marginal rule broke ties at the fifth position using retrieval rank on nine confirmation questions.

Both policies use the original retrieval order when handing paragraphs to a reader. The entropy rule uses all ten strictly above the pooled development median of 3.3940577572991883 nats and MAP five otherwise. The threshold and selection files were written before scoring their evidence. Development and confirmation each contain 60 questions per dataset. These are previously studied cohorts. [Protocol](protocol.md) and [threshold](gate.json).

The scorer reproduced all archived MAP and first-five complete and recall outcomes on both cohorts, as well as every development all-ten outcome. Per-dataset intervals use 20,000 paired group bootstrap draws. Uniform random-five evidence is integrated over all 252 subsets. Exact random-widening expectations keep the number widened fixed in each dataset. Paragraph count controls do not enforce equal prompt length. [Summary](evidence_summary.json) and [question-level scores](evidence_per_question.jsonl).

The [selection export](selections.jsonl) contains 720 rows keyed by cohort, dataset, question ID, and policy arm. Its SHA-256 is `d8c6e2c0021b8c32a64ed38fc91a37ed958e1e6c895c2d1b3aad586af10a9307`. The [manifest](manifest.json) records input and decision hashes. To replay from this folder, run `python -B replay.py freeze`, `python -B replay.py select`, then `python -B score.py`. These commands use only local archives.
