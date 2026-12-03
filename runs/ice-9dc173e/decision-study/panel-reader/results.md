# Does selecting evidence improve Gemma's answers?

On ordinary MiniLM retrieval, choosing five paragraphs from ten with GPT-4.1 mini raised Gemma answer F1 by 4.38 points on MuSiQue. The group-bootstrap interval was +0.47 to +9.67. The QASPER point estimate rose 2.49 points, with an interval spanning zero. Repeating the intervention on Stage-A-filtered HyDE pools gave positive point estimates on both datasets, also with intervals spanning zero. All four comparisons used the same 100 training questions per dataset.

| Ten-paragraph pool | Dataset | First-five F1 | Selected-five F1 | Paired change, 95% interval | F1 gains / losses / ties | Exact matches, first → selected |
| --- | --- | ---: | ---: | --- | --- | --- |
| MiniLM | MuSiQue | 7.64 | 12.02 | +4.38 [+0.47, +9.67] | 22 / 8 / 70 | 2 → 5 |
| MiniLM | QASPER | 29.50 | 31.99 | +2.49 [−2.12, +7.28] | 22 / 23 / 55 | 16 → 17 |
| Stage-A-filtered HyDE | MuSiQue | 9.51 | 12.82 | +3.31 [−0.46, +7.58] | 19 / 10 / 71 | 3 → 5 |
| Stage-A-filtered HyDE | QASPER | 32.83 | 37.40 | +4.56 [−0.61, +10.08] | 29 / 21 / 50 | 19 → 19 |

The selector also increased the fraction of answers Gemma attempted. On MiniLM evidence, abstentions fell from 61 to 45 on MuSiQue and from 17 to 9 on QASPER. The selected five contained complete annotated evidence for 31 versus 20 MuSiQue questions, and 51 versus 37 QASPER questions. The two QASPER arms averaged 719 and 617 reader prompt tokens, respectively. Equal paragraph counts allowed different input lengths. On MuSiQue the two MiniLM arms averaged 773 and 769 prompt tokens.

Each comparison used the same model server, answer instructions, decoding configuration and canonical answer scorer. The reader saw five source paragraphs in their original retrieval order, relabeled P1 through P5. It never received reference answers, selection decisions or gold support labels. When both arms chose exactly the same five paragraphs, one response served both. There were 31 such pairs on MiniLM and 25 on filtered HyDE. PACE ICE job 7430565 produced 744 unique Gemma completions and 800 scored arm outcomes. The previous stages of the job completed before the paired reader began.

The 95% intervals resample 86 groups of MuSiQue questions connected by subquestion ID or 95 QASPER papers. They are marginal intervals for each comparison and condition on one selector output and one reader response per unique prompt. Both retrieval pools reuse the same questions. An independent split would test whether the observed gains persist.

The [MiniLM scores](7430565-dense/summary.json) and [filtered HyDE scores](7430565/summary.json) include prompt and completion counts, exact-match intervals, abstentions, format failures and complete evidence. The [MiniLM question results](7430565-dense/per_question.jsonl) and [filtered question results](7430565/per_question.jsonl) identify every selected source paragraph, response and score. The [protocol](protocol.md) gives the commands to verify the saved completions.
