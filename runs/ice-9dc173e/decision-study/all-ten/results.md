# All ten MiniLM paragraphs versus Jev's five

PACE job 7438086 generated 120 all-ten Gemma answers on the previously evaluated confirmation slice. The comparison reuses the 240 archived five-paragraph outcomes. Each question uses the same pinned retriever, reader, decoding settings, answer instruction, and original retrieval order. This is a follow-up analysis on the same questions.

| Dataset | Reader input | Answer F1 | Exact / 60 | Abstained / 60 | Mean prompt tokens | Mean output tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue | First five | 9.40% | 1 | 30 | 735.9 | 37.3 |
| MuSiQue | Jev five | 13.23% | 2 | 24 | 743.9 | 40.4 |
| MuSiQue | All ten | 11.43% | 2 | 24 | 1372.8 | 47.1 |
| QASPER | First five | 22.13% | 3 | 10 | 714.5 | 47.9 |
| QASPER | Jev five | 29.14% | 6 | 5 | 774.8 | 51.0 |
| QASPER | All ten | 32.76% | 8 | 8 | 1297.5 | 64.7 |

The primary comparison is Jev-five minus all-ten token F1. Nominal 95% intervals use 10,000 paired bootstrap draws grouped by MuSiQue subquestion component or QASPER paper.

- MuSiQue F1 difference was +1.80 points (-1.54 to +5.31). Jev gained F1 on 13 questions and lost it on 13. Its reader prompts used 45.8% fewer tokens on average.
- QASPER F1 difference was -3.62 points (-10.37 to +2.70). Jev gained F1 on 15 questions and lost it on 16. Its reader prompts used 40.3% fewer tokens on average.

The Jev arm used one previously measured selector call per question (estimated $0.02745 total). The all-ten arm incurred zero selector charges. Reader tokens measure reader workload; the original runs do not establish a dollar rate for PACE GPU time. No additional Jev calls were made. No equivalence or noninferiority margin was set.

[Paired metrics](outputs/summary.json) · [Question-level outcomes](outputs/per_question.jsonl)
