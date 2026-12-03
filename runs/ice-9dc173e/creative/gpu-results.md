# Fresh reader experiments

PACE ICE job 7430565 evaluated 100 frozen training questions per dataset with Gemma 3 4B. Each comparison used the same server and scoring code.

## MuSiQue answer instructions

| Retrieval | Answer instruction | Exact / 100 | Token F1 | Abstentions |
| --- | --- | ---: | ---: | ---: |
| MiniLM | original | 9 | 12.51% | 42 |
| MiniLM | short | 18 | 28.60% | 2 |
| Raw HyDE | original | 5 | 11.06% | 45 |
| Raw HyDE | short | 26 | 34.20% | 3 |

The short instruction requested just the name, date, number or phrase in the answer field. Evidence, citation requirements and abstention policy were held fixed within each pair. [Paired comparisons](short-answer/7430565/summary.json)

## QASPER rank fusion

| Retrieval | Complete evidence in reader context / 100 | Exact / 100 | Token F1 | Abstentions |
| --- | ---: | ---: | ---: | ---: |
| Raw HyDE | 56 | 17 | 35.01% | 11 |
| BM25 + MiniLM | 56 | 18 | 37.77% | 11 |
| BM25 + MiniLM + HyDE | 65 | 17 | 33.62% | 15 |

The QASPER reader used the original prompt with each ranking. [Paired comparisons and paper-level bootstrap intervals](fusion-answers/7430565/summary.json)

## Retrying after an archived dense answer abstained

Each rule retains the original dense answer on questions where the first attempt answered. Each starts a second generation on the same previously unanswered questions. All scores below use the entire 100-question cohort.

| Dataset | Second retrieval | Answers recovered | Final exact / 100 | Final token F1 |
| --- | --- | ---: | ---: | ---: |
| MuSiQue | same dense evidence | 1 / 42 | 9 | 12.76% |
| MuSiQue | raw HyDE evidence | 14 / 42 | 8 | 14.85% |
| QASPER | same dense evidence | 0 / 12 | 19 | 33.22% |
| QASPER | raw HyDE evidence | 11 / 12 | 21 | 38.63% |
