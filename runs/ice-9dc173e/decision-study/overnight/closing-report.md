# 13-hour decision-model experiment report

Updated 2026-12-01 16:04 UTC. Scheduled cutoff 2026-12-01 16:04 UTC.

Jev improved multi-hop evidence selection against both independent rerankers. On confirmation MuSiQue it preserved full supporting evidence on 34/60 questions, versus 24 for BGE, 19 for MS MARCO MiniLM and 18 for ordinary retrieval. With the 3B reader, Jev beat BGE by 6.84 answer-F1 points (95% paired interval +1.97 to +12.46). Both arms had low exact accuracy, 2/60 and 0/60, respectively. On confirmation QASPER both approaches produced 3/60 exact answers with the 3B reader, and their F1 difference was 0.17 points (−5.40 to +6.17).

The new Qwen and reranker experiments ran on the local CPU. The 240 hosted Jev decisions came from saved responses. The independent fresh cohort evaluated open selection policies. [Preregistered reader comparison](reader-size/protocol.md) · [Complete reader results](reader-size/results.md).

## Which selector kept the evidence?

Each comparison used the same ten candidates and passed five paragraphs onward. Complete means that every paragraph in at least one annotated support set was retained.

| Cohort | Dataset | Questions | First five | Reranker five | Jev five | Jev-only / reranker-only |
|---|---|---:|---:|---:|---:|---:|
| dev | musique | 60 | 11 | 10 | 28 | 18 / 0 |
| dev | qasper | 60 | 26 | 32 | 33 | 1 / 0 |
| confirmation | musique | 60 | 18 | 19 | 34 | 15 / 0 |
| confirmation | qasper | 60 | 23 | 32 | 36 | 5 / 1 |

The larger BGE reranker provides a second independent comparator on the same questions.

| Cohort | Dataset | BGE | Jev | Jev minus BGE, percentage points (95% interval) |
|---|---|---:|---:|---:|
| dev | musique | 22 | 28 | +10.0 (+3.4, +17.2) |
| dev | qasper | 30 | 33 | +5.0 (+0.0, +11.3) |
| confirmation | musique | 24 | 34 | +16.7 (+6.5, +28.8) |
| confirmation | qasper | 32 | 36 | +6.7 (+0.0, +15.0) |

[BGE evidence comparison](bge/summary.json) and [cluster sign-flip sensitivity check](paired-check.md).

[Figure with paired uncertainty](evidence-comparison.png). Jev retained complete support on 131 of the 139 questions where the original ten contained it. Gold-assisted swaps can repair the remaining eight. Another 101 need evidence outside the original ten. [Question-level diagnostic](oracle/selections.jsonl)

## Can fewer Jev calls preserve evidence?

On confirmation, the reranker's fifth-to-sixth score gap determined whether to call Jev. The cutoff was fitted on the first cohort and compares within each dataset.

| Dataset | Jev calls / 60 | Never call | Gated | Always call | Random calls, expected |
|---|---:|---:|---:|---:|---:|
| musique | 38 | 19 | 30 | 34 | 28.5 |
| qasper | 24 | 32 | 35 | 36 | 33.6 |

The gate called Jev on 62/120 confirmation questions and recovered complete evidence on 65. Always calling Jev recovered 70 and the cross-encoder alone recovered 51. The within-dataset intervals for the gate's advantage over randomly choosing the same number of calls both cross zero. [Call policy and intervals](call-gate/summary.json)

In another test, switching from Jev's most likely set to its five highest individual inclusion probabilities changed 56 of the 120 confirmation sets. Both policies recovered complete evidence on 70. Widening uncertain selections to all ten recovered one additional complete set. [Decision results](decision/results.md)

## Search outside the original ten

All 5,934 additional paragraph scores are available. Complete-support counts follow for the 60 confirmation questions per dataset.

| Dataset | Jev | Widen on entropy | Widen on entropy, keep three Jev passages | Always rerank whole bundle |
|---|---:|---:|---:|---:|
| musique | 34 | 30 | 33 | 16 |
| qasper | 36 | 34 | 38 | 32 |

[Wider-search protocol](expand/protocol.md) and [paired comparisons](expand/summary.json).

## Can a small local model learn from Jev?

The student learned weights for paragraph and paragraph-pair features from Jev's development probabilities. It uses the standard cross-encoder at inference. The shuffled control permutes Jev's labels across training questions.

| Cohort | Dataset | Questions | Reranker | Student | Student without pair features | Shuffled teacher |
|---|---|---:|---:|---:|---:|---:|
| confirmation | musique | 60 | 19 | 25 | 20 | 15 |
| confirmation | qasper | 60 | 32 | 32 | 32 | 24 |
| fresh | musique | 47 | 15 | 16 | 13 | 11 |
| fresh | qasper | 59 | 29 | 29 | 29 | 26 |

On newly drawn questions, the student's six-question confirmation lead on MuSiQue narrowed to one (three gains, two losses). Both selectors recovered all required evidence on the same number of QASPER questions. The frozen five-of-ten policy could not run on one seven-paragraph paper. [Fresh question-level comparison](student/fresh-summary.json).

[Student protocol](student/protocol.md), [independent verification](student/verification.md), and [paired confirmation intervals](student/confirmation-summary.json).

## Reader outcomes

Pinned Gemma has 688 saved distinct requests. 426 distinct requested prompts still lack a verified completion.

The PACE collector retried through the experiment window. [SSH and job-submission log](reader/collector.log).

| Cohort | Dataset | Arm | Completed / 60 | F1 | Exact matches |
|---|---|---|---:|---:|---:|
| dev | musique | first_five | 60 | 7.97% | 1 |
| dev | musique | jev_map | 60 | 11.24% | 1 |
| dev | musique | reranker | 9 | pending | pending |
| dev | musique | jev_entropy | 36 | pending | pending |
| dev | musique | all_ten | 0 | pending | pending |
| dev | qasper | first_five | 60 | 39.36% | 13 |
| dev | qasper | jev_map | 60 | 42.20% | 12 |
| dev | qasper | reranker | 8 | pending | pending |
| dev | qasper | jev_entropy | 24 | pending | pending |
| dev | qasper | all_ten | 0 | pending | pending |
| confirmation | musique | first_five | 60 | 9.40% | 1 |
| confirmation | musique | jev_map | 60 | 13.23% | 2 |
| confirmation | musique | reranker | 11 | pending | pending |
| confirmation | musique | jev_entropy | 60 | 12.95% | 2 |
| confirmation | musique | all_ten | 60 | 11.43% | 2 |
| confirmation | qasper | first_five | 60 | 22.13% | 3 |
| confirmation | qasper | jev_map | 60 | 29.14% | 6 |
| confirmation | qasper | reranker | 4 | pending | pending |
| confirmation | qasper | jev_entropy | 60 | 32.23% | 8 |
| confirmation | qasper | all_ten | 60 | 32.76% | 8 |

[Paired reader results](reader/summary.json), [answers on questions where Jev recovered missing evidence](answer-gains.md), [held-out budget control](reader/gate.md), and [citation outcomes](reader/citations.md).

## Local Qwen answer comparison

Qwen2.5-1.5B-Instruct runs on the local CPU. The following paired comparison uses only questions completed for every core arm on this reader.

[Complete three-arm comparison with confidence intervals](core-results.md).

240/240 completed three-arm questions. 687/687 distinct core requests checked in. Status: complete.

| Cohort | Dataset | Completed | Reader arm | F1 | Exact matches |
|---|---|---:|---|---:|---:|
| dev | musique | 60 | first_five | 18.33% | 8 |
| dev | musique | 60 | jev_map | 27.94% | 13 |
| dev | musique | 60 | cross_encoder | 23.58% | 11 |
| dev | musique | 60 | all_ten | 28.39% | 14 |
| dev | qasper | 60 | first_five | 35.62% | 12 |
| dev | qasper | 60 | jev_map | 41.18% | 14 |
| dev | qasper | 60 | cross_encoder | 37.61% | 14 |
| dev | qasper | 60 | all_ten | 36.31% | 14 |
| confirmation | musique | 60 | first_five | 21.74% | 9 |
| confirmation | musique | 60 | jev_map | 27.39% | 12 |
| confirmation | musique | 60 | cross_encoder | 20.48% | 8 |
| confirmation | musique | 60 | all_ten | 28.53% | 13 |
| confirmation | qasper | 60 | first_five | 22.41% | 4 |
| confirmation | qasper | 60 | jev_map | 31.36% | 7 |
| confirmation | qasper | 60 | cross_encoder | 31.13% | 7 |
| confirmation | qasper | 60 | all_ten | 31.93% | 7 |

[Paired scores and uncertainty](second-reader/summary.json).

On confirmation, sending all ten paragraphs to Qwen scored 28.53% F1 on MuSiQue and 31.93% on QASPER, versus 27.39% and 31.36% with Jev's five. The five-paragraph reader prompts used 45.2% and 39.6% fewer tokens. Both paired intervals for the answer difference include zero. The selector also consumes tokens, so these percentages apply only to the reader.

## Jev versus BGE with two answer readers

468 distinct reader responses are included in the latest verified checkpoint. The comparison covers 60 planned questions per dataset.

| Dataset | Reader | Paired questions | Jev F1 | BGE F1 | Jev minus BGE (95% paired interval) | Exact matches, Jev / BGE |
|---|---|---:|---:|---:|---:|---:|
| musique | 1.5B | 60 | 27.39% | 20.30% | +7.10 (-3.33, +18.00) | 12 / 9 |
| musique | 3B | 60 | 9.66% | 2.82% | +6.84 (+1.97, +12.46) | 2 / 0 |
| qasper | 1.5B | 60 | 31.36% | 31.42% | -0.06 (-1.84, +2.03) | 7 / 7 |
| qasper | 3B | 60 | 17.37% | 17.19% | +0.17 (-5.40, +6.17) | 3 / 3 |

[Answer-F1 figure](answers-comparison.png) · [Pairing, confidence intervals and token counts](reader-size/results.md) · [Contribution of answers and abstentions](reader-size/abstentions.md).

## Additional scheduled comparisons

Qwen produced 240 valid evidence choices. It chose the first five displayed labels 197 times. The passages had been assigned to labels in a frozen randomized order. On confirmation, the small Qwen selector recovered complete evidence on 6/60 MuSiQue and 18/60 QASPER questions, versus Jev's 34/60 and 36/60. [Matched display-position control](display-control/results.md).

The separately frozen fresh primary comparison finished for 28 MuSiQue and 36 QASPER questions. With the same local Qwen answer reader, BGE evidence beat open-Qwen evidence 34.59% to 21.40% F1 on MuSiQue and 39.37% to 23.09% on QASPER. The QASPER paired interval excludes zero. These outcomes concern the open selector. Hosted Jev was evaluated on the two earlier cohorts. [Fresh reader results](fresh-open/reader-results.md).

The secondary analysis covered all 106 fresh questions eligible for a five-of-ten decision. On the 47 MuSiQue questions, the open Qwen selector, BGE, and the student recovered 4, 17 and 16 complete evidence sets; corresponding answer F1 was 19.29%, 29.42% and 19.28%. On the 59 QASPER questions, evidence counts were 16, 28 and 29, with answer F1 of 20.61%, 34.62% and 33.31%. The separate 64-question primary analysis retained its original denominator. [Full secondary results](fresh-open/recovery/results.md).

- [hop-reader/results.md](hop-reader/results.md)
- [local-selector/results.md](local-selector/results.md)
- [display-control/results.md](display-control/results.md)
- [display-control/rotation-results.md](display-control/rotation-results.md)
- [rating-control/results.md](rating-control/results.md)
- [fresh-open/results.md](fresh-open/results.md)
- [fresh-open/reader-results.md](fresh-open/reader-results.md)
- [fresh-open/recovery/results.md](fresh-open/recovery/results.md)
- [bge/README.md](bge/README.md)
- [rerank/audit.md](rerank/audit.md)
- [runtime-health/health.json](runtime-health/health.json)

Moving the first five passages to the end of the display kept only 17 of 160 originally selected paragraph slots across 32 questions. Qwen nevertheless repeated 145 of 160 numeric-label slots. On 24 questions it chose labels 1–5 in both orders, which gave it two disjoint sets of passages. [Paired source identities](display-control/rotation-per-question.jsonl).

A second representation asked Qwen to rate every paragraph from zero to three. It assigned all ten paragraphs the same score on 61/64 displays. Its apparent accuracy under ties came from the rule used to break them. [Exhaustive tie-rule check](rating-control/verification.md).

The two hosted-Jev comparisons used previously studied cohorts, each with 60 observations per dataset. The later open-policy comparison used fresh questions and excluded prior papers and connected question families. The confidence intervals in linked files resample papers or connected question families. Answer scores and evidence coverage measure different outcomes.


Verified 2,118 new local model responses. The total excludes cross-encoder scores, archived hosted decisions, and the 145 earlier local answers reused in the reader-size comparison. No new paid API calls were needed. [Per-experiment counts and result hashes](verification.json).

Poteto-mode's *Explain the Number* principle shaped the matched five-paragraph comparisons and the separate all-ten budget control. *Prove It Works* shaped the independent replay of raw responses, paragraph identities and scores. [Timestamped decisions](decisions.tsv).
