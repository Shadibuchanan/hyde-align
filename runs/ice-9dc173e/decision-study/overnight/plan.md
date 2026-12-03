# Overnight decision-model study

Start 2026-12-01 03:04 UTC. End 2026-12-01 16:04 UTC (10:04 a.m. Chicago). The 240 previously studied questions comprise 60 per dataset in each of two disjoint cohorts. Results on reused questions describe these cohorts. All new experiments use saved Jev requests or local model inference.

1. **Same-budget comparison.** Compare the five paragraphs chosen by Jev and a pinned MS MARCO MiniLM cross-encoder among the same ten. Primary outcome is whether the five include a whole annotated supporting set. Secondary outcomes are Gemma token F1, exact match and abstention. Preserve original retrieval order for both arms. Count paired gains and losses and report uncertainty by question family or paper.
2. **Decision decoding.** Compare the five from Jev's most likely joint choice with the five selected by summing each paragraph's probability across all joint choices. A separate gate sends the ten original paragraphs when joint-choice entropy exceeds the median on the first cohort. Report realized receiving rate and comparison to random allocation at the same rate. Record rounding of returned probabilities.
3. **Diagnose where questions are lost.** Tabulate four mutually exclusive stages per question in this order: no complete annotated set in the ten; complete support possible at five but missed by Jev; Jev found complete support and Gemma missed exact match; Jev found complete support and Gemma exactly matched a reference. Explicitly count any gold sets feasible only above five as a separate stage. Report exact matches without complete annotated support too.
4. **Gold-assisted repair diagnostic.** When Jev misses evidence available in five, force a complete annotated set into its five with the fewest substitutions. Break ties by best sum of original retrieval ranks, then lexicographic rank order. Leave its five intact elsewhere. Reuse identical reader requests and evaluate changed pairs separately. This measures whether correcting those specific omissions helps the reader. It uses labels and is never a deployable competitor.

Use dataset-specific scores throughout. Keep uncertainty for paired differences, and separate evidence coverage, downstream answer scores and token cost. Never substitute a different reader into a paired comparison. Record distinct successful prompts and any blocked inference separately. Periodically checkpoint, verify row joins and hashes and archive the outcome in this folder.

## Follow-ups added during the run

* After checking the retrieval ceiling, test whether Jev uncertainty identifies which questions justify a new search outside the ten paragraphs. [Wider-search protocol](expand/protocol.md)
* Test whether a small gap at the reranker's five-paragraph cutoff identifies when to pay for Jev. [Call policy](call-gate/protocol.md)
* Replicate the evidence comparison against a larger BGE reranker. [BGE protocol](bge/protocol.md)
* Run a second, separately scored local answer reader over all 240 questions. Within each question, compare Jev, the retriever and the MS MARCO reranker on that same backend. [CPU reader](second-reader/README.md)
* After observing Gemma's tendency to cite only the final hop, compare the original prompt with a multi-step citation instruction for both selectors. [Prompt experiment](hop-reader/)
