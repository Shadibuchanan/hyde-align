# Stage A milestone measurements

Figures 2 and 3 in the final report use the Group 14 milestone's `metrics.tex`. The values below are transcribed from its retrieval, Stage A, answer and runtime tables. Each benchmark contributed 100 training questions and three generated hypotheses per question. These are the measurements behind the paper figures; this directory does not contain the original per-hypothesis receipts.

| Final report measurement | MuSiQue | QASPER |
| --- | ---: | ---: |
| Figure 2: BM25 recall@10 (%) | 62.1 | 60.5 |
| Figure 2: dense recall@10 (%) | 70.8 | 62.3 |
| Figure 2: HyDE recall@10 (%) | 72.1 | 60.4 |
| Figure 2: HyDE + Jev recall@10 (%) | 72.7 | 60.4 |
| Figure 3: kept | 144 | 145 |
| Figure 3: kept, marked uncertain | 143 | 154 |
| Figure 3: dropped | 13 | 1 |
| Section 4.1: dense / HyDE recall@5 (%) | 54.5 / 55.3 | 43.2 / 46.8 |
| Section 4.1: dense / raw HyDE Gemma answer F1 (0–100) | 12.6 / 13.3 | 32.7 / 36.7 |
| Section 4.6: HyDE generation per question, median / p95 (s) | 1.7 / 2.3 | 2.3 / 2.3 |
| Section 4.6: Jev check per request, median / p95 (s) | 0.12 / 0.16 | 0.12 / 0.15 |
| Section 4.6: Jev input tokens | 204,930 | 227,954 |

For Figure 2, plot one bar per retrieval method for each dataset using the four recall@10 rows. For Figure 3, stack the three mutually exclusive decision counts to 300 for each dataset. Both kept categories proceed to retrieval. At the recorded rate of $0.042 per million input tokens, the 600 checks cost an estimated $0.0182 in total. This excludes Gemma generation and retrieval.

The [five-passage training counts](training-control.csv) record a different metric: how often the first five passages contain an entire annotated evidence set. The [earlier MuSiQue BM25/MiniLM replay](../../results/milestone-100/) and the [development-set Stage B comparison](../retrieval-comparison/README.md) have separate artifacts.
