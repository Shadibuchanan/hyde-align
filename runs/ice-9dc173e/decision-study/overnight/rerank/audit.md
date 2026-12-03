# Which MuSiQue support did Jev recover?

Jev alone retained a complete annotated chain on 33 of 120 questions across the two slices. The MiniLM reranker alone retained one on zero. Both succeeded on 29 and neither succeeded on 58. Their selected sets differed on 114 questions. Of the 38 annotated steps Jev recovered in its 33 exclusive wins, **22 supplied the final answer and 16 were bridges**. On every two-hop win the reranker already had the bridge and Jev supplied the terminal paragraph.

| Cohort | Hops | Jev-only complete | Added bridges only | Added terminal only | Added both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 2 | 8 | 0 | 8 | 0 |
| Development | 3 | 7 | 2 | 3 | 2 |
| Development | 4 | 3 | 3 | 0 | 0 |
| Confirmation | 2 | 6 | 0 | 6 | 0 |
| Confirmation | 3 | 5 | 4 | 1 | 0 |
| Confirmation | 4 | 4 | 2 | 2 | 0 |

If every annotated step within a question had an equal chance of being the one MiniLM missed, keeping the observed number of misses per question would yield 14.17 terminal misses in expectation. We observed 22. The 14 two-hop wins belonged to 14 separate native question clusters across the slices. This descriptive control assumes exchangeable steps, and the composed question itself can make one step easier to retrieve.

Across all 120 questions, Jev uniquely selected 38 annotated bridges and 31 terminal paragraphs. MiniLM uniquely selected four bridges and one terminal paragraph. Those counts include questions where neither selector completed the chain. Only 68 of the 120 ten-passage pools contained the whole chain. [Case-level classifications](audit_cases.jsonl) · [Counts and controls](audit_counts.json)

## How the cases were classified

The script checked the native MuSiQue file against the SHA-256 in each frozen slice. For every question, it verified that the native support indices matched the exported gold set and that candidate titles and bodies matched their source indices. Each native subquestion mapped to a distinct annotated paragraph. The final subquestion supplied the recorded answer. For every earlier node, the script verified a path to the final node using the explicit dependency references in the native subquestions.

Before classifying, the script assigned the two sets neutral labels independently per question with a fixed salted hash. The classifier saw those labels, the source passages and the native steps. It assigned step roles and calculated control outcomes before the reporting stage restored selector identities. This produces a reproducible, identity-masked classification. The analyst already knew the aggregate outcome, and no independent human judged whether an unannotated paragraph could also answer a subquestion. Run `python -B audit.py` to regenerate the case and count files. [Audit implementation](audit.py)

## Two cases checked against passage text

The example rule picked the lowest hop count exhibiting a single rescued step of each role and used the blinded case hash to break ties. Both examples came from development.

- **A missing terminal paragraph.** The question asks which Russian region contains Dmitry Borisovich's birthplace. Both sets included his biography, which names Rostov. Jev also selected the Rostov passage, which identifies Yaroslavl Oblast. The additional passage ranked fourth in retrieval and eighth in the selector's randomized display. Its title shares no content word with the question. Native question ID `2hop__144784_623159`.
- **A missing bridge.** The question asks whom Grant Park honors in the largest city of the state containing radio station WEKL. Both sets retained the WEKL and Grant Park passages. Jev also selected the Georgia municipalities passage, which identifies Atlanta as the state's most populous municipality. The added paragraph ranked seventh in retrieval and eighth in the randomized display. Native question ID `3hop1__131820_59747_48534`. [Frozen source export](../../validation/musique.jsonl)

## Could simpler cues account for the result?

**Question and title overlap.** A selector ranking by Jaccard overlap of question and title content words, with retrieval order breaking ties, completed 19/120 chains and 4/33 exclusive-win cases. Only 7/38 recovered titles shared a content word with the question. Across 87 within-question comparisons between a recovered annotated passage and a displaced MiniLM passage, the recovered title scored higher 9 times, tied 43 times and scored lower 35 times. These comparisons share questions and passages. A more involved lexical strategy remains plausible. The normalized title of 16 recovered passages occurred in MiniLM's retained titles or bodies, so another passage could supply a lexical cue to the needed entity.

**Repeated passages and annotation specificity.** None of the 33 exclusive-win pools contained two identical normalized bodies. Two contained a near-duplicate pair at word-set Jaccard ≥0.90. Neither pair included the recovered paragraph. Fourteen pools repeated at least one title, and five of the 38 recovered passages had the same normalized title as a passage MiniLM kept. The 38 recovered steps corresponded to 37 distinct native subquestion IDs and 37 distinct normalized bodies. The native step's literal answer also occurred somewhere in MiniLM's retained titles or text in 16/38 cases. A literal occurrence can be incidental, but it limits what a missing gold ID establishes about answerability.

**Displayed positions.** Rescued passages appeared at every displayed position and every retrieval rank from one to ten. Taking the first five displayed passages completed 9/120 chains. Searching all 252 possible fixed patterns of five displayed positions after seeing the annotations achieved at most 17/120. A separate control reassigned Jev's actual five displayed positions across questions within each cohort and hop count. Across 20,000 seeded permutations, it completed 12.43 chains on average, with a central 95% range of 7 to 18 and a maximum of 26. Jev completed 62. These checks weaken an explanation based solely on display position. Rerunning Jev with multiple fresh shuffles on each question would test its sensitivity to order directly.

**Chance swaps.** Keeping the paragraphs both selectors accepted and uniformly reassigning the disputed paragraphs in five-paragraph sets produced an exact expectation of 44.30 complete chains across the 120 questions. Uniformly choosing any five of ten produced 8.66. These are descriptive baselines. The 33 exclusive wins were defined using the outcome, so we draw no independent significance claim from that subset.

The native annotations support both final-step recovery and bridge recovery. The audit cannot establish which reasoning process produced the selections, whether all alternative valid evidence was annotated, or whether a reader used the rescued paragraphs. [Evidence comparison and intervals](README.md)
