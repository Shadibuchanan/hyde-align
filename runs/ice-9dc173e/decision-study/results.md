# Does a decision model help RAG?

The project's Stage B asks a decision model to select compatible source evidence. We tested Jev 1.14.0 and GPT-4.1 mini (snapshot 2025-04-14) on standard MiniLM retrieval, and separately tested GPT selection with filtered HyDE retrieval.

## Jev versus a standard paragraph reranker

On the first 60 MuSiQue questions, Jev selected a complete annotated support set 28 times and the MS MARCO MiniLM cross-encoder did so 10 times. On a separate 60, the counts were 34 and 19. Jev retained complete evidence in every MuSiQue case where the cross-encoder did. Both selected five from the same ten. On QASPER the counts were much closer, at 33 versus 32 and 36 versus 32. These are evidence-selection outcomes. [Paired results and confidence intervals](overnight/rerank/summary.json) · [Reader experiments and current status](overnight/report.md)

The larger BGE reranker recovered complete supporting evidence on 22/60 and 24/60 MuSiQue questions. Jev led by six and ten on the respective cohorts, with no losses. The paired 95% cluster-bootstrap intervals for the differences were +3.4 to +17.2 and +6.5 to +28.8 percentage points. On QASPER, BGE recovered 30 and 32 complete sets versus Jev's 33 and 36. [BGE per-question results](overnight/bge/per_question.jsonl) · [BGE comparisons](overnight/bge/summary.json)

On confirmation MuSiQue, the local Qwen2.5-1.5B reader gave 12/60 exact answers with Jev evidence, 8/60 with MS MARCO, and 9/60 with ordinary first-five retrieval. Jev's token-F1 lead over MS MARCO was +6.91 points (paired 95% interval −2.43 to +17.20). On confirmation QASPER, Jev and MS MARCO both gave 7/60 exact answers and differed by +0.23 F1 points (−2.27 to +2.90). [Complete three-arm Qwen comparison](overnight/core-results.md)

With BGE as the comparator, Jev improved MuSiQue answer F1 by 7.10 points for the 1.5B reader (−3.33 to +18.00) and by 6.84 for the 3B reader (+1.97 to +12.46). The 3B reader scored 9.66% with Jev and 2.82% with BGE. It abstained on 31 and 38 of 60 questions and produced two and zero exact matches. On QASPER, the 3B reader scored 17.37% and 17.19% with three exact matches each. The paired differences give no clear evidence that reader size changed Jev's advantage. [Preregistered reader comparison](overnight/reader-size/protocol.md) · [Question-level scores](overnight/reader-size/per_question.jsonl)

The open Qwen selector chose the first five displayed labels on 197/240 decisions. Rotating the same passages on 32 questions preserved only 17/160 selected paragraph slots. A follow-up that requested a separate score for each passage gave identical scores to all ten passages on 61/64 displays. In a separate fresh sample, BGE supplied better evidence than the open Qwen selector and gave the same reader higher answer F1. These fresh results cover open policies; the Jev head-to-head used the two earlier cohorts. [Position-control results](overnight/display-control/rotation-results.md) · [Rating-control results](overnight/rating-control/results.md) · [Fresh full-cohort results](overnight/fresh-open/recovery/results.md)

## Fresh confirmation of Jev on standard RAG

After comparing selectors on the initial development slice, we froze Jev and drew 120 new questions with no previously evaluated MuSiQue subquestion IDs or QASPER papers. Both arms kept five of the same ten MiniLM paragraphs. The primary outcome counted questions for which those five paragraphs contained an entire annotated evidence set.

| Fresh questions | Complete evidence in first five | Complete evidence in Jev's five | Cases gained / lost | Complete evidence available among all ten |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue | 18/60 | 34/60 | 16 / 0 | 36/60 |
| QASPER | 23/60 | 36/60 | 13 / 0 | 37/60 |

Jev recovered a complete set on 29 additional questions. It kept a complete set for every question where the baseline already had one. All 120 live decisions returned five valid choices. Jev selector usage on this fresh slice corresponds to $0.02745 at published rates. Across the two 120-question slices the Jev selector cost totals approximately $0.05481, excluding retrieval and answer generation. [Frozen policy and outputs](confirmation/results/) · [Fresh-slice eligibility](confirmation-inputs/eligibility.json)

| Fresh Gemma answers | First-five token F1 | Jev token F1 | Paired F1 change in points (95% interval) | Exact matches, first five → Jev |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue | 9.40% | 13.23% | +3.83 (−1.83 to +10.17) | 1/60 → 2/60 |
| QASPER | 22.13% | 29.14% | +7.01 (−0.92 to +15.59) | 3/60 → 6/60 |

The primary evidence-coverage gains were +26.7 percentage points on MuSiQue (paired 95% interval +16.1 to +37.7) and +21.7 on QASPER (+11.8 to +32.8). Gemma produced four additional exact matches overall. Both dataset-specific answer-F1 intervals include zero, so the confirmation establishes improved evidence selection while the size of the reader benefit remains uncertain. PACE job 7437426 completed successfully; local replay verified 238 distinct Gemma completions covering 240 arm outcomes. [Verified confirmation results](confirmation/results.md)

As a follow-up on the same 120 questions, Gemma also read all ten MiniLM paragraphs. Jev's five versus all ten scored 13.23% versus 11.43% token F1 on MuSiQue (+1.80 points, paired 95% interval −1.54 to +5.31) and 29.14% versus 32.76% on QASPER (−3.62 points, −10.37 to +2.70). Jev reduced mean reader prompt tokens by 45.8% and 40.3%, respectively. These intervals leave answer-quality superiority and equivalence unresolved. The selector adds a separate API call; reader-token savings alone do not establish lower end-to-end cost. [Verified all-ten comparison](all-ten/results.md)

## Direct Jev comparison

Each method kept five paragraphs from the same ten MiniLM candidates. The two model arms saw the same question, paragraph text, titles and blinded display order. Jev chose among the 252 legal sets of five. GPT returned a list of labels, with invalid lists falling back to retrieval order.

| Complete evidence on development questions | First five | GPT-selected five | Jev-selected five | Jev vs. first five, paired 95% interval in points |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue | 11/60 | 23/60 | 28/60 | +28.3 (+16.7 to +40.7) |
| QASPER | 26/60 | 33/60 | 33/60 | +11.7 (+4.6 to +20.7) |

Jev recovered 24 complete evidence sets missed by the baseline and lost zero. Relative to GPT, Jev gained seven and lost two on MuSiQue (+8.3 points, paired 95% interval 0 to +18.3) and gained one and lost one on QASPER (0 points, −5 to +5). On the nine MuSiQue questions where GPT supplied an invalid list, Jev had four complete sets versus one after the GPT fallback. The selection interface contributed to the observed difference.

All 120 Jev responses came from the pinned live model and returned a valid set. Recorded usage at published selector rates corresponded to $0.02736 for Jev and $0.07376 for GPT, or about $0.000228 and $0.000615 per question respectively. The baseline incurs no selector fee. The figures exclude retrieval and Gemma inference. [Three-arm results and token totals](jev/heldout/summary.json) · [Protocol and pricing sources](jev/README.md)

Gemma's answer F1 on the first-five, GPT and Jev arms was 7.97%, 9.78% and 11.24% on MuSiQue. On QASPER it was 39.36%, 38.01% and 42.20%. Relative to the first five, Jev gained 3.27 points on MuSiQue (paired 95% interval +1.00 to +5.84) and 2.84 on QASPER (−2.36 to +7.58). Exact-match counts were 1, 1 and 1 on MuSiQue and 13, 13 and 12 on QASPER. Both Jev–GPT answer-F1 intervals include zero. The reader reused 18 identical prompts and generated 102 new answers for Jev. [Verified three-arm answer comparison](three-way/reader-results.md)

We froze Jev 1.14.0 for confirmation before drawing fresh questions. Jev led or tied on the primary evidence endpoint, had lower measured selector cost than GPT, and neither dataset met the specified answer-F1 harm criterion. These findings supported a further evaluation; they did not establish reader noninferiority. [Frozen policy](confirmation/results/policy.json)

## Held-out evidence selection on ordinary RAG

We froze the procedure and selected 60 previously unused development questions per benchmark before evaluating either. The MuSiQue slice has 20 questions per hop count (two, three and four); the QASPER slice spans 54 papers. These slices share no question IDs with their training cohorts. QASPER also shares no training papers, and MuSiQue shares no training subquestion IDs. Neither test uses HyDE. The other 440 questions of each development manifest remain reserved.

| Development set | Complete evidence in first five / 60 | Complete evidence in decision-selected five / 60 | Gained / lost | Net gain, percentage points (paired 95% interval) | Complete in all ten / 60 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue | 11 | 23 | 12 / 0 | +20.0 (+9.2 to +31.7) | 32 |
| QASPER | 26 | 33 | 8 / 1 | +11.7 (+3.1 to +21.8) | 34 |

The decision model recovered 20 evidence sets that the first five missed and lost one that the first five contained. Both datasets passed the prespecified criterion of a positive nominal paired 95% interval. The score credits only complete annotated evidence sets. It makes no judgment about whether another five paragraphs could also answer the question. Invalid decisions kept the original five on nine MuSiQue and one QASPER question. [Frozen protocol](validation/protocol.md) · [MuSiQue scores](validation/musique/summary.json) · [QASPER scores](validation/qasper/summary.json)

One held-out MuSiQue question asks for the source of the river into which the Caledon flows. MiniLM ranked its two annotated paragraphs first and eighth. The selector retained both, bringing the second link into the five-paragraph context. The selector could use both paragraph titles and bodies. MiniLM originally ranked paragraph bodies, so this comparison includes the benefit of making titles available at selection time.

On held-out MuSiQue, Gemma's answer F1 changed from 7.97% to 9.78% (+1.81 points, paired 95% interval −1.06 to +4.57). On QASPER it changed from 39.36% to 38.01% (−1.35 points, −6.55 to +4.01). Exact matches stayed at 1/60 and 13/60, respectively. Job 7431973 completed, and independent local scoring reproduced all 240 arm outcomes from 228 distinct completions. [Verified held-out reader results](dev-reader/results.md)

On the 20 questions where the selector newly recovered complete evidence, answer F1 improved on nine, tied on seven and fell on four. MuSiQue contributed seven improvements among 12 recovered cases; QASPER contributed two among eight. This post-hoc breakdown describes only questions that gained evidence.

Two independent, blinded AI reviewers judged 5 of the 20 first-five answers and 11 of the 20 GPT-selected answers substantively correct. Seven questions gained a correct answer and one lost it. Answers judged both correct and fully supported increased from 3 to 7. Exact match credited two answers in each arm. The audit covers a favorable subgroup selected for evidence recovery; it cannot establish an overall semantic-accuracy gain. [Blinded audit and grades](blind-audit/results.md)

The fresh confirmation plan specifies how a policy chosen after this three-way comparison must be evaluated on previously unused questions. [Confirmation plan](three-way/confirmation.md)

## Choosing five paragraphs from ten

Each comparison starts with the same ten paragraphs per question. The baseline keeps the retriever's first five. The decision model sees the question and ten randomly ordered paragraphs with titles. Its instruction asks for five that jointly support answering the question, accounting for linked facts, restrictions and redundant evidence. Its inputs omit retrieval ranks, gold labels and reference answers. We scored against the original evidence annotations only after selection. A question counts as complete when the five paragraphs contain an entire accepted evidence set.

| Starting retriever | Dataset | Retriever's first five / 100 | Decision model's five / 100 | Gained / lost | Paired 95% interval for gain, percentage points | Complete in all ten / 100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Standard MiniLM | MuSiQue | 20 | 31 | 11 / 0 | +5.3 to +17.2 | 37 |
| Standard MiniLM | QASPER | 37 | 51 | 16 / 2 | +6.0 to +22.4 | 53 |
| Filtered HyDE | MuSiQue | 21 | 31 | 10 / 0 | +4.1 to +16.8 | 44 |
| Filtered HyDE | QASPER | 38 | 55 | 18 / 1 | +9.5 to +25.3 | 56 |

Each dataset in this table contains 100 frozen training questions. The retrieval variants reuse those questions. Intervals use 20,000 paired cluster-bootstrap draws, by paper for QASPER and by connected subquestion IDs for MuSiQue. They describe the measured samples and are unadjusted for multiple comparisons.

If the model returned fewer than five distinct legal labels, the policy kept the retriever's first five. This fallback occurred on 22 MuSiQue and 2 QASPER dense pools, and on 19 MuSiQue and 0 QASPER filtered-HyDE pools. Twenty dense-pool prompts were byte-identical to a previously judged prompt and reused the corresponding decision. An initial interrupted request batch may have incurred duplicate calls. The saved decision counts cannot establish billing.

[Standard MiniLM results](panel/dense/summary.json) · [Filtered HyDE results](panel/summary.json) · [Selection code](panel/evidence_selector.py) · [Scoring code](panel/evaluate.py)

## Did Gemma answer better with the selected evidence?

PACE job 7430565 ran one pinned Gemma 3 4B reader with the same prompt and scoring in each condition. Each arm supplied five paragraphs in their original retrieval order. Identical reader inputs shared a completion. The reader completed 744 distinct prompts representing 800 arm outcomes on 200 training questions.

| Retriever | Dataset | Token F1, first five → decision five | Paired change in F1 points (95% interval) | Exact matches / 100, first five → decision five |
| --- | --- | ---: | ---: | ---: |
| Standard MiniLM | MuSiQue | 7.64% → 12.02% | +4.38 (+0.47 to +9.67) | 2 → 5 |
| Standard MiniLM | QASPER | 29.50% → 31.99% | +2.49 (−2.12 to +7.28) | 16 → 17 |
| Filtered HyDE | MuSiQue | 9.51% → 12.82% | +3.31 (−0.46 to +7.58) | 3 → 5 |
| Filtered HyDE | QASPER | 32.83% → 37.40% | +4.56 (−0.61 to +10.08) | 19 → 19 |

All four training comparisons gained mean token F1. Only the ordinary MiniLM MuSiQue comparison had a nominal paired 95% F1 interval entirely above zero. These results answer the fixed five-paragraph budget question. The archived ten-paragraph baselines gave the reader a larger context budget. On ordinary MiniLM, decision-selected QASPER prompts averaged 719 tokens versus 617 for the baseline. MuSiQue averaged 773 versus 769. A secondary control choosing the five longest paragraph bodies by word count recovered complete evidence for 11 MuSiQue and 39 QASPER questions, versus 31 and 51 with the decision model. [Standard MiniLM answer comparison](panel-reader/7430565-dense/summary.json) · [Filtered HyDE answer comparison](panel-reader/7430565/summary.json)

For context, the earlier MiniLM system that sent all ten paragraphs to Gemma scored 12.71% F1 on MuSiQue and 33.22% on QASPER. Both exceed the new selected-five scores. A five-paragraph reader comparison also adds a selector call that reads ten paragraphs. The experiment does not establish a reduction in total inference cost. [Earlier ten-paragraph answer results](../full-results.md)

## Other decision policies

We also tested a smaller pretrained relevance model that greedily adds paragraphs conditioned on previously selected text. On the same filtered-HyDE pools it recovered complete evidence for 19 MuSiQue and 39 QASPER questions, versus 21 and 38 for the retriever's first five. [Pretrained selector results](stage-b/results.md)

A separate learned router decided whether to accept the initial dense answer or spend a retry on HyDE. At the same retry budgets, the fixed abstention-first rule scored 16.19% and 38.87% token F1 on MuSiQue and QASPER. The cross-fitted learned router scored 16.10% and 37.78%. On these samples, the strongest decision-model evidence is for choosing source paragraphs. [Learned router results](learned-router/results.md)
