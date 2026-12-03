# Full training-set HyDE results

Each row compares the same 100 questions before and after OpenAI passage filtering.

| Dataset | Metric | Raw HyDE | Filtered HyDE | Improved | Worsened | Tied |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| musique | recall@5 | 53.00% | 53.92% | 11 | 8 | 81 |
| musique | complete_support@5 | 20.00% | 21.00% | 2 | 1 | 97 |
| musique | ndcg@5 | 51.72% | 51.84% | 15 | 15 | 70 |
| musique | recall@10 | 71.17% | 71.33% | 7 | 7 | 86 |
| musique | complete_support@10 | 43.00% | 44.00% | 3 | 2 | 95 |
| musique | ndcg@10 | 60.14% | 59.81% | 17 | 22 | 61 |
| qasper | recall@5 | 43.65% | 44.15% | 1 | 0 | 99 |
| qasper | complete_support@5 | 38.00% | 38.00% | 0 | 0 | 100 |
| qasper | ndcg@5 | 31.33% | 31.65% | 2 | 0 | 98 |
| qasper | recall@10 | 62.43% | 62.43% | 0 | 0 | 100 |
| qasper | complete_support@10 | 56.00% | 56.00% | 0 | 0 | 100 |
| qasper | ndcg@10 | 38.00% | 38.12% | 2 | 0 | 98 |

musique used runs/full-musique-raw-7418681 for raw HyDE. The judge dropped 93 passages. 13 questions fell back to the original query.

qasper used runs/full-qasper-raw-7419487 for raw HyDE. The judge dropped 3 passages. 0 questions fell back to the original query.

## Answer quality

| Dataset | Method | Token F1 | Exact match | Abstentions | Invalid JSON |
| --- | --- | ---: | ---: | ---: | ---: |
| musique | bm25 | 6.88% | 3.00% | 48 | 7 |
| musique | dense | 12.71% | 9.00% | 42 | 6 |
| musique | hyde | 12.94% | 6.00% | 43 | 5 |
| qasper | bm25 | 32.44% | 18.00% | 6 | 2 |
| qasper | dense | 33.22% | 19.00% | 12 | 9 |
| qasper | hyde | 35.41% | 17.00% | 11 | 3 |
