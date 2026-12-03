# Fresh open evidence selection

The source cohort excludes prior MuSiQue subquestion components and QASPER papers. Complete evidence requires selecting an entire annotated support set. Each QASPER question belongs to a distinct paper. The Qwen selector has frozen weights and a fixed five-of-ten action space. These scores evaluate the open Qwen policy.

| Dataset | Policy | Scored / frozen questions | Complete evidence | Mean max-set recall |
| --- | --- | ---: | ---: | ---: |
| musique | first_five | 47/47 | 11/47 | 56.74% |
| musique | minilm | 47/47 | 15/47 | 65.07% |
| musique | bge | 47/47 | 17/47 | 71.28% |
| musique | qwen | 28/47 | 4/28 | 53.87% |
| musique | all_ten | 47/47 | 24/47 | 80.50% |
| qasper | first_five | 60/60 | 26/60 | 46.83% |
| qasper | minilm | 60/60 | 30/60 | 55.72% |
| qasper | bge | 60/60 | 28/60 | 51.55% |
| qasper | qwen | 36/60 | 11/36 | 32.56% |
| qasper | all_ten | 60/60 | 33/60 | 60.99% |

| Dataset | Matched contrast | Questions | Complete support change, points (95% CI) | Gained / lost |
| --- | --- | ---: | ---: | ---: |
| musique | qwen_minus_bge | 28 | -25.00 (-50.00, -6.67) | 2 / 9 |
| musique | qwen_minus_minilm | 28 | -17.86 (-39.29, +0.00) | 2 / 7 |
| musique | qwen_minus_first_five | 28 | -17.86 (-33.33, -5.00) | 1 / 6 |
| musique | bge_minus_minilm | 47 | +4.26 (-4.00, +13.64) | 3 / 1 |
| qasper | qwen_minus_bge | 36 | -25.00 (-38.89, -11.11) | 0 / 9 |
| qasper | qwen_minus_minilm | 36 | -27.78 (-41.67, -13.89) | 0 / 10 |
| qasper | qwen_minus_first_five | 36 | -16.67 (-30.56, -2.78) | 1 / 7 |
| qasper | bge_minus_minilm | 60 | -3.33 (-10.00, +3.33) | 1 / 3 |

MuSiQue contains 20 two-hop, 20 three-hop and all seven eligible four-hop questions. The 13-question shortfall reflects prior-group exclusions. One frozen QASPER paper has seven source paragraphs. Both independent rerankers can score it, while the fixed five-of-ten Qwen action space applies to the other 59. The all-ten row uses all seven available paragraphs on that paper. Dataset means weight the observed questions equally. Qwen rows cover only actual completions; paired contrasts use the same questions for both arms. Nominal 95% intervals use 20,000 cluster-bootstrap samples with no multiplicity adjustment.

[Protocol](protocol.md) · [Question-level evidence](evidence-per-question.jsonl) · [Paired statistics](evidence-summary.json) · [Dense retrieval validation](retrieval-validation.json) · [Descriptive hop breakdown plan](hop-breakdown-protocol.md)
