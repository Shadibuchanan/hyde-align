# HyDE answer and passage-selection controls

All comparisons use the original frozen training samples. The 500-question development sets are reserved for a separate evaluation.

## Final answers

Gemma 3 4B answers each question with raw HyDE evidence, filtered HyDE evidence, and the annotated evidence alone. Identical raw and filtered prompts share an answer. Changed prompts get paired fresh answers using the pinned model and vLLM settings.

| Dataset | Evidence | Exact matches / 100 | Token F1 | Abstentions | Invalid JSON |
| --- | --- | ---: | ---: | ---: | ---: |
| MuSiQue | raw | 6 | 13.06% | 42 | 5 |
| MuSiQue | filtered | 6 | 12.03% | 44 | 7 |
| MuSiQue | gold | 4 | 15.53% | 37 | 6 |
| QASPER | raw | 17 | 35.41% | 11 | 3 |
| QASPER | filtered | 17 | 35.41% | 11 | 3 |
| QASPER | gold | 15 | 41.91% | 15 | 2 |

On MuSiQue, filtering changed the packed prompt for 49 questions. Exact matches gained: 1. Exact matches lost: 1. The gold-only prompt contained a complete annotated evidence set for 100/100 questions.
Repeating the same raw prompt on the new GPU for 49 questions produced 0 exact-match gains and 0 losses versus the archived raw answers.

On QASPER, filtering changed the packed prompt for 2 questions. Exact matches gained: 0. Exact matches lost: 0. The gold-only prompt contained a complete annotated evidence set for 100/100 questions.
Repeating the same raw prompt on the new GPU for 2 questions produced 0 exact-match gains and 0 losses versus the archived raw answers.

An exact match means the answer matches at least one accepted reference after lowercasing and removing punctuation, English articles, and extra whitespace. Token F1 gives partial credit for overlapping words. Invalid model responses count as abstentions.

In the archived baseline, MiniLM retrieved evidence directly from each question. Gemma scored 9/100 exact matches and 12.71% token F1 on MuSiQue, and 19/100 exact matches and 33.22% token F1 on QASPER. The earlier run used the same question sets and a different GPU. [Baseline results](../full-results.md)

One MuSiQue question asks when West Virginia joined the Union. With the annotated evidence, Gemma answered “West Virginia was admitted to the Union on June 20, 1863.” The reference is “June 20, 1863”. The date is correct, but the extra words cost the exact match.

For QASPER questions with multiple evidence annotations, the gold condition uses the first eligible annotation. All gold paragraphs use document order and the original context budget.

## Matched random passage removal

On 100 MuSiQue questions, the judge recovered a complete evidence set in the top ten for 44% of questions. The exact expectation for random selection was 43%. Of 1,000 random trials, 338 matched or exceeded the judge. The central 95% of random trials spanned 41% to 45%.

For each question the control keeps exactly as many generated passages as the judge did. Only 38/100 questions allow a choice of which passages to retain. Both methods use the original question when every passage is removed. The control reproduced all 100 raw and filtered reference rankings before measuring random subsets.
