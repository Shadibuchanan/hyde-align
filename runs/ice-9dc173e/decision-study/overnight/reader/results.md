# Gemma reader results

The frozen cohorts contain 60 MuSiQue and 60 QASPER questions each. Rebuilding the prompts and scoring the saved raw responses reproduced all 688 distinct archived completions. The requested arms need 1114 distinct prompts. Results currently cover 688, with 426 remaining.

Inference uses `google/gemma-3-4b-it` at revision `093f9f388b31de276ce2de164bdc2081324b9767`, vLLM 0.10.1.1, bfloat16, temperature zero and the archived JSON answer schema. Prompts preserve original retrieval order. Cohorts and policies share a response only for identical input bytes and paragraph identities.

| Cohort | Dataset | Reader policy | Scored / 60 | Mean token F1 | Exact matches | Abstentions | Mean prompt tokens |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| dev | musique | First five | 60 | 7.97% | 1 | 26 | 769.0 |
| dev | musique | GPT five | 60 | 9.78% | 1 | 19 | 764.4 |
| dev | musique | Jev joint mode | 60 | 11.24% | 1 | 18 | 778.4 |
| dev | musique | All ten | 0 | pending | pending | pending | pending |
| dev | musique | Jev marginal five | 40 | pending | pending | pending | pending |
| dev | musique | Jev entropy gate | 36 | pending | pending | pending | pending |
| dev | musique | Cross-encoder five | 9 | pending | pending | pending | pending |
| dev | musique | Gold repair | 57 | pending | pending | pending | pending |
| dev | qasper | First five | 60 | 39.36% | 13 | 8 | 628.1 |
| dev | qasper | GPT five | 60 | 38.01% | 13 | 4 | 691.6 |
| dev | qasper | Jev joint mode | 60 | 42.20% | 12 | 8 | 702.2 |
| dev | qasper | All ten | 0 | pending | pending | pending | pending |
| dev | qasper | Jev marginal five | 36 | pending | pending | pending | pending |
| dev | qasper | Jev entropy gate | 24 | pending | pending | pending | pending |
| dev | qasper | Cross-encoder five | 8 | pending | pending | pending | pending |
| dev | qasper | Gold repair | 59 | pending | pending | pending | pending |
| confirmation | musique | First five | 60 | 9.40% | 1 | 30 | 735.9 |
| confirmation | musique | Jev joint mode | 60 | 13.23% | 2 | 24 | 743.9 |
| confirmation | musique | All ten | 60 | 11.43% | 2 | 24 | 1372.8 |
| confirmation | musique | Jev marginal five | 37 | pending | pending | pending | pending |
| confirmation | musique | Jev entropy gate | 60 | 12.95% | 2 | 24 | 941.4 |
| confirmation | musique | Cross-encoder five | 11 | pending | pending | pending | pending |
| confirmation | musique | Gold repair | 58 | pending | pending | pending | pending |
| confirmation | qasper | First five | 60 | 22.13% | 3 | 10 | 714.5 |
| confirmation | qasper | Jev joint mode | 60 | 29.14% | 6 | 5 | 774.8 |
| confirmation | qasper | All ten | 60 | 32.76% | 8 | 8 | 1297.5 |
| confirmation | qasper | Jev marginal five | 29 | pending | pending | pending | pending |
| confirmation | qasper | Jev entropy gate | 60 | 32.23% | 8 | 7 | 1124.3 |
| confirmation | qasper | Cross-encoder five | 4 | pending | pending | pending | pending |
| confirmation | qasper | Gold repair | 59 | pending | pending | pending | pending |

The table below estimates Jev joint mode minus cross-encoder, marginal minus joint mode, entropy minus joint mode, joint mode minus all ten, and gold repair minus joint mode. The gold arm uses annotated evidence to repair Jev omissions. An identification range allows every unknown F1 to take any value from zero to one. Equal prompts cancel exactly. A paired interval requires every difference to be known. Nominal 95% intervals use 10,000 bootstrap draws grouped by paper or MuSiQue question component.

| Cohort | Dataset | Difference in token F1 | Unresolved pairs | Delta (95% CI), points | Identification range, points |
| --- | --- | --- | ---: | ---: | ---: |
| dev | musique | Jev joint mode minus Cross-encoder five | 51 | pending | -74.65 to +10.35 |
| dev | musique | Jev marginal five minus Jev joint mode | 20 | pending | -5.22 to +28.12 |
| dev | musique | Jev entropy gate minus Jev joint mode | 24 | pending | -2.89 to +37.11 |
| dev | musique | Jev joint mode minus All ten | 60 | pending | -88.76 to +11.24 |
| dev | musique | Gold repair minus Jev joint mode | 3 | pending | -0.77 to +4.23 |
| dev | qasper | Jev joint mode minus Cross-encoder five | 52 | pending | -44.75 to +41.92 |
| dev | qasper | Jev marginal five minus Jev joint mode | 24 | pending | -17.19 to +22.81 |
| dev | qasper | Jev entropy gate minus Jev joint mode | 36 | pending | -25.48 to +34.52 |
| dev | qasper | Jev joint mode minus All ten | 60 | pending | -57.80 to +42.20 |
| dev | qasper | Gold repair minus Jev joint mode | 1 | pending | +0.00 to +1.67 |
| confirmation | musique | Jev joint mode minus Cross-encoder five | 49 | pending | -70.62 to +11.04 |
| confirmation | musique | Jev marginal five minus Jev joint mode | 23 | pending | -5.23 to +33.10 |
| confirmation | musique | Jev entropy gate minus Jev joint mode | 0 | -0.28 (-1.21, +0.50) |  |
| confirmation | musique | Jev joint mode minus All ten | 0 | +1.80 (-1.54, +5.31) |  |
| confirmation | musique | Gold repair minus Jev joint mode | 2 | pending | -0.08 to +3.26 |
| confirmation | qasper | Jev joint mode minus Cross-encoder five | 56 | pending | -65.86 to +27.48 |
| confirmation | qasper | Jev marginal five minus Jev joint mode | 31 | pending | -15.24 to +36.42 |
| confirmation | qasper | Jev entropy gate minus Jev joint mode | 0 | +3.08 (-1.32, +8.72) |  |
| confirmation | qasper | Jev joint mode minus All ten | 0 | -3.62 (-10.37, +2.70) |  |
| confirmation | qasper | Gold repair minus Jev joint mode | 1 | pending | -0.78 to +0.89 |

The development and confirmation cohorts were previously evaluated. Their labels refer to the original study design. Restricting summaries to complete cohorts avoids bias from selectively reporting among reused prompts. The gold repair contrast measures changing the selected evidence on these specific questions.

[Question outcomes](per_question.jsonl) · [Paired estimates](summary.json) · [Citation coverage](citations.md) · [Gate versus uniform random widening](gate.md) · [PACE collector log](collector.log)
