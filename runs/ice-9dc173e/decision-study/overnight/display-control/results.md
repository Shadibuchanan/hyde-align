# First five displayed versus model selections

Each row uses the same questions for every available arm. First displayed uses the frozen blinded order. Counts show complete annotated evidence. Agreements count exactly identical five-paragraph sets.

| Cohort | Dataset | Observed / planned | First displayed | Qwen | Jev | Qwen agrees with display | Qwen minus display, pp (95% CI) | Jev minus display, pp (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| confirmation | musique | 60 / 60 | 5 | 6 | 34 | 43 | +1.67 (+0.00 to +5.36) | +48.33 (+33.33 to +63.08) |
| confirmation | qasper | 60 / 60 | 18 | 18 | 36 | 53 | +0.00 (+0.00 to +0.00) | +30.00 (+19.05 to +41.38) |
| dev | musique | 60 / 60 | 4 | 4 | 28 | 46 | +0.00 (-5.00 to +5.00) | +40.00 (+26.79 to +54.00) |
| dev | qasper | 60 / 60 | 15 | 15 | 33 | 55 | +0.00 (+0.00 to +0.00) | +30.00 (+18.64 to +41.38) |
| fresh | musique | 28 / 47 | 3 | 4 | unobserved | 25 | +3.57 (+0.00 to +13.04) | unobserved |
| fresh | qasper | 36 / 59 | 11 | 11 | unobserved | 32 | +0.00 (+0.00 to +0.00) | unobserved |

The fresh cohort has no hosted Jev decisions. The control was prompted by the first 35 archived-cohort Qwen decisions. A high agreement measures sensitivity to which paragraphs received labels 1 through 5. The control alone cannot identify the cause. [Frequency, recall and paired comparisons](control-summary.json) and [question-level positions](control-per-question.jsonl).
