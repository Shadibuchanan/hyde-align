# Fresh Qwen reader comparison

The matched three-arm analysis covers 64/64 question blocks. Completion status is released-partial.
Of 106 eligible questions, 64 had verified selector responses and 64 had all three reader arms. Unresolved requests contribute no score.

| Dataset | Reader passages | Questions | F1 | Exact matches | Abstentions | Mean prompt / output tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| musique | qwen | 28 | 21.40% | 5 | 3 | 771.8 / 66.1 |
| musique | bge | 28 | 34.59% | 9 | 4 | 799.0 / 77.8 |
| musique | student | 28 | 18.57% | 4 | 3 | 793.6 / 72.7 |
| qasper | qwen | 36 | 23.09% | 4 | 3 | 673.2 / 47.2 |
| qasper | bge | 36 | 39.37% | 6 | 4 | 744.8 / 57.6 |
| qasper | student | 36 | 36.56% | 6 | 3 | 766.8 / 56.8 |

The Qwen selector and reader share weights. BGE and the development-trained frozen student each use a separate passage-selection model. Each question supplies the same retrieval-ordered five-passage budget in all arms.

[Frozen reader protocol](reader-protocol.md) · [Paired F1, exact-match and abstention differences](answer-summary.json) · [Question-level predictions](answer-per-question.jsonl)
