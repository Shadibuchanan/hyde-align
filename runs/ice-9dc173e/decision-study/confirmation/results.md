# Fresh confirmation with Jev 1.14.0

Each arm gave Gemma five paragraphs from the same ten MiniLM candidates. The table shows paired changes in percentage points with nominal 95% cluster-bootstrap intervals.

| Dataset | Outcome | First five | Jev five | Paired change [95% interval] |
| --- | --- | ---: | ---: | ---: |
| MuSiQue | Complete evidence | 30.00% | 56.67% | +26.67 [+16.07, +37.70] |
| MuSiQue | Evidence recall | 64.72% | 81.39% | +16.67 [+11.35, +22.37] |
| MuSiQue | Answer F1 | 9.40% | 13.23% | +3.83 [-1.83, +10.17] |
| MuSiQue | Exact match | 1.67% | 3.33% | +1.67 [-3.51, +7.81] |
| MuSiQue | Abstention | 50.00% | 40.00% | -10.00 [-22.03, +1.75] |
| QASPER | Complete evidence | 38.33% | 60.00% | +21.67 [+11.76, +32.79] |
| QASPER | Evidence recall | 44.96% | 65.38% | +20.42 [+11.07, +30.91] |
| QASPER | Answer F1 | 22.13% | 29.14% | +7.01 [-0.92, +15.59] |
| QASPER | Exact match | 5.00% | 10.00% | +5.00 [-1.72, +12.28] |
| QASPER | Abstention | 16.67% | 8.33% | -8.33 [-16.39, +0.00] |

MuSiQue contributed 60 questions from 48 clusters. Jev gained complete evidence on 16 and lost it on 0. The saved selector responses cost $0.013851 at list price ($0.000231 per question).

QASPER contributed 60 questions from 51 clusters. Jev gained complete evidence on 13 and lost it on 0. The saved selector responses cost $0.013595 at list price ($0.000227 per question).

PACE job 7437426 produced 238 distinct completions for 240 arm outcomes. Local replay verified the remote summary and every per-question score. [Summary](results/reader/summary.json) · [Per-question results](results/reader/per_question.jsonl) · [Frozen policy](results/policy.json)
