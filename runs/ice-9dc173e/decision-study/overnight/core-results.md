# Qwen answers from five selected paragraphs

All 240 questions have outputs from the same local Qwen2.5-1.5B-Instruct Q4_K_M reader in all three conditions. Within each question the methods supplied five paragraphs from the same ten. Exact match counts normalized reference matches. F1 gives partial credit for answer-token overlap. Intervals use 20,000 paired draws of MuSiQue question families or QASPER papers.

| Cohort | Dataset | F1, first five | F1, MS MARCO | F1, Jev | Jev − MS MARCO F1 points (95% CI) | Exact matches, first / MS MARCO / Jev |
|---|---|---:|---:|---:|---:|---:|
| dev | musique | 18.33% | 23.58% | 27.94% | +4.35 (-3.16, +12.90) | 8 / 11 / 13 |
| dev | qasper | 35.62% | 37.61% | 41.18% | +3.57 (-2.11, +9.88) | 12 / 14 / 14 |
| confirmation | musique | 21.74% | 20.48% | 27.39% | +6.91 (-2.43, +17.20) | 9 / 8 / 12 |
| confirmation | qasper | 22.41% | 31.13% | 31.36% | +0.23 (-2.27, +2.90) | 4 / 7 / 7 |

[Paired changes versus both controls](core-results.json) · [Per-question predictions](second-reader/per_question.jsonl).
