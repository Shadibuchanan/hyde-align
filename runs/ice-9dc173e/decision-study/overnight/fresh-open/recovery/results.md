# Secondary fresh recovery

Results use complete matched questions. The separately sealed primary comparison covers 64 questions.

| Scope | Dataset | Eligible | Evidence pairs | Full evidence Qwen / BGE / student | Reader triples | F1 Qwen / BGE / student |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| recovery_only | musique | 19 | 19 | 0 / 6 / 6 | 19 | 16.19% / 21.79% / 20.34% |
| recovery_only | qasper | 23 | 23 | 5 / 8 / 8 | 23 | 16.73% / 27.18% / 28.21% |
| all_available_secondary | musique | 47 | 47 | 4 / 17 / 16 | 47 | 19.29% / 29.42% / 19.28% |
| all_available_secondary | qasper | 59 | 59 | 16 / 28 / 29 | 59 | 20.61% / 34.62% / 33.31% |

[Paired differences and cluster-bootstrap intervals](summary.json) · [Verified question-level data](per-question.jsonl) · [Recovery protocol](protocol.md)
