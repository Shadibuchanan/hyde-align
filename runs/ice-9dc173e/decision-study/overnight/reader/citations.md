# Which support did Gemma actually cite?

For each answer, map the cited `P1`, `P2`, … labels back to the paragraph IDs shown in that exact prompt. Bracketed paragraph labels such as `[P2]` also resolve. A citation-complete response gives a nonempty answer, declines to abstain, and cites every paragraph in at least one annotated support set. Extra citations are allowed. This outcome measures citation coverage against the benchmark annotations. It does not establish whether the response itself is correct.

| Cohort | Dataset | Policy | Complete input | Answered | Complete citations | Exact and complete citations | At least one invalid label |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| dev | musique | first_five | 11 | 34 | 1 | 0 | 1 |
| dev | musique | gpt_five | 23 | 41 | 1 | 0 | 0 |
| dev | musique | jev_map | 28 | 42 | 1 | 0 | 1 |
| dev | qasper | first_five | 26 | 52 | 22 | 7 | 1 |
| dev | qasper | gpt_five | 33 | 56 | 28 | 9 | 0 |
| dev | qasper | jev_map | 33 | 52 | 26 | 8 | 0 |
| confirmation | musique | all_ten | 36 | 36 | 1 | 0 | 0 |
| confirmation | musique | first_five | 18 | 30 | 0 | 0 | 0 |
| confirmation | musique | jev_entropy | 34 | 36 | 3 | 0 | 1 |
| confirmation | musique | jev_map | 34 | 36 | 3 | 0 | 1 |
| confirmation | qasper | all_ten | 37 | 52 | 31 | 6 | 3 |
| confirmation | qasper | first_five | 23 | 50 | 18 | 2 | 0 |
| confirmation | qasper | jev_entropy | 37 | 53 | 33 | 6 | 1 |
| confirmation | qasper | jev_map | 36 | 55 | 31 | 4 | 0 |

Each displayed row covers 60 questions. The table omits policies with pending reader responses. A passage can legitimately support an answer despite being absent from the benchmark annotations. This exploratory analysis uses the same 10,000 paired group bootstrap draws as the answer analysis.

[Counts and paired differences](citations.json) · [Question-level resolved citations](citations_per_question.jsonl)

## Did Gemma cite the earlier steps of a MuSiQue question?

MuSiQue provides an ordered decomposition and a supporting paragraph for each step. The following counts condition on Jev selecting all required support and Gemma returning a nonempty answer without abstaining. A final-only case cites the last step and none of the distinct earlier support paragraphs. Additional citations outside the annotations can also appear.

| Cohort | Complete inputs | Answered among complete | Cited final only | Cited every step |
| --- | ---: | ---: | ---: | ---: |
| dev | 28 | 24 | 15 | 1 |
| confirmation | 34 | 20 | 13 | 3 |

[Counts for each citation pattern](multihop_citations.json)
