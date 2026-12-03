# Per-paragraph usefulness ratings under relabeling

64/64 raw rating responses, 32/32 questions in complete four-stratum rounds, 0 additional responses. Status complete.

Every question has the same ten paragraphs in two orders. The joint-enum decisions are from the preregistered rotation. This follow-up reuses those questions.

| Method | Complete, original | Complete, rotated | Recall, original | Recall, rotated |
| --- | ---: | ---: | ---: | ---: |
| Ratings, retrieval-rank ties | 13.00 | 13.00 | 59.1% | 59.1% |
| Ratings, display-label ties | 6.00 | 5.00 | 39.3% | 34.1% |
| Joint enum | 5.00 | 6.00 | 38.2% | 40.6% |
| First five retrieval ranks | 13.00 | 13.00 | 59.1% | 59.1% |
| Ratings, uniform cut-tie expectation | 5.64 | 5.61 | 36.9% | 36.7% |

| Method | Same paragraph slots | Same numeric label slots | Identical paragraph sets |
| --- | ---: | ---: | ---: |
| Ratings, retrieval-rank ties | 158/160 | 77/160 | 30/32 |
| Ratings, display-label ties | 2/160 | 158/160 | 0/32 |
| Joint enum | 17/160 | 145/160 | 0/32 |
| First five retrieval ranks | 160/160 | 76/160 | 32/32 |

| Diagnostic | Original | Rotated |
| --- | ---: | ---: |
| Invalid ratings | 0 | 0 |
| Tie across fifth and sixth | 32 | 32 |
| All ten ratings identical | 30 | 31 |
| Retrieval-tiebroken result equals first five | 30 | 31 |
| First five with a tied boundary | 30 | 31 |
| Changing the tie rule changes the paragraph set | 32 | 32 |
| Retrieval-tiebroken result equals joint enum | 0 | 0 |

Across both displays, constant vectors contained ten zeroes on 0 requests, ten ones on 4, ten twos on 57, and ten threes on 0.

The retrieval-rank tie rule can recover first-five performance from an uninformative response. The uniform expectation averages all equally rated completions of the fifth-place tie. Evidence uses the best matching annotated set; no new reader answers were generated.
