# Fixed rank fusion on the frozen training questions

On QASPER, combining BM25, MiniLM and raw HyDE retrieved complete evidence for 65 of 100 questions. Raw HyDE and the BM25–MiniLM combination each retrieved complete evidence for 56. On MuSiQue, the three-method combination and raw HyDE each retrieved complete evidence for 43 questions.

| Cohort | Method | Recall@10 | Complete support@10 | nDCG@10 |
|---|---|---:|---:|---:|
| MuSiQue | BM25 | 62.08% | 25% | .5213 |
| | MiniLM | 70.75% | 37% | .6039 |
| | Raw HyDE | 71.17% | 43% | .6014 |
| | BM25 + MiniLM | 72.83% | 40% | .5935 |
| | All three | 74.00% | 43% | .6037 |
| QASPER | BM25 | 60.48% | 52% | .3551 |
| | MiniLM | 62.25% | 53% | .3646 |
| | Raw HyDE | 62.43% | 56% | .3800 |
| | BM25 + MiniLM | 67.22% | 56% | .4070 |
| | All three | 72.82% | 65% | .4649 |

Adding raw HyDE to BM25 + MiniLM on QASPER gained complete evidence for 13 questions and lost it for four. The gain of 9 percentage points had a paired 95% interval of +1.01 to +17.17 points. Recall rose 5.60 points (−1.17 to +12.70). On MuSiQue, adding HyDE gained complete evidence for nine questions and lost it for six, a 3-point difference (−4 to +10).

## Protocol

For every candidate, sum `1 / (60 + rank)` over the constituent lists, using their saved one-based ranks. Each ranker has weight one. Sort by the exact rational sum in descending order, breaking ties by ascending original numeric paragraph index. Return ten candidates per question. Fusion reads no relevance scores or judgments and requires no new generation or embedding calls on the archived rankings. A fresh three-ranker pipeline would still need its HyDE generations. The BM25 + MiniLM variant requires no generated passages.

All metrics are question means. For a reference evidence set, recall is the fraction of its members in the first ten. Complete support is one if all members occur in the first ten. Binary nDCG sums the retrieved evidence hits discounted by `1 / log2(rank + 1)`, divided by the ideal discounted sum at ten. For QASPER, score each annotated evidence set independently and take the highest value for each metric. Each MuSiQue question has a single evidence set.

Each paired percentile interval uses 20,000 resamples with NumPy seed 7417094. MuSiQue resamples questions within each of the three hop-count strata. QASPER resamples its 95 papers, keeping the questions belonging to each sampled paper together and recomputing the question-weighted mean. Intervals describe cohort variability and are unadjusted for the multiple comparisons. Both cohorts use training questions. This experiment measures retrieval in supplied candidate pools.

## Reproduce

From the repository root, run `python runs/ice-9dc173e/creative/fusion/evaluate.py` with Python 3 and NumPy (run with 1.26.4). The evaluator checks 200 frozen question IDs against the training manifests and their saved hashes. All 600 rankings contain each supplied candidate exactly once. MuSiQue has 20 candidates per question. QASPER has 14 to 175. All 3,600 constituent metric values at cutoffs five and ten match the archived per-question scores within 1e-12. Each constituent mean at ten also matches its published summary within 1e-12.

The evaluator writes [all paired contrasts and intervals](results.json), [per-question scores and fused indexes](per_question.csv), and [QASPER's ordered top tens](qasper_top10.jsonl). The QASPER export contains the original numeric index and paragraph ID for each rank. Its method names are `fusion` for all three inputs and `two_way` for BM25 + MiniLM.
