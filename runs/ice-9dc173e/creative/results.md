# Where to change the RAG pipeline

These exploratory experiments use the same 100 training questions per dataset as the earlier [passage-filtering study](../followups/results.md). A changed reader prompt was motivated by inspecting MuSiQue outputs on this sample. Held-out questions are reserved for confirmation.

## Combining retrieval methods

Each method ranked the same candidate paragraphs for a question. Each paragraph then received a score of 1/(60 + rank) from each participating method. We summed those scores and kept ten paragraphs. This fixed rule uses only rank positions. HyDE generated text is used to search, and Gemma reads the retrieved source paragraphs.

| Questions with complete annotated evidence in the top ten / 100 | Raw HyDE | BM25 + MiniLM | BM25 + MiniLM + HyDE |
| --- | ---: | ---: | ---: |
| MuSiQue | 43 | 40 | 43 |
| QASPER | 56 | 56 | 65 |

Adding HyDE to the two-method ranking on QASPER gained complete evidence for 13 questions and lost it for four. The nominal 95% paired interval for the net gain, resampling papers, was +1.0 to +17.2 percentage points. On MuSiQue the gain versus two methods was three questions, with a paired interval of −4 to +10 points. These intervals describe an exploratory analysis with several comparisons. [Paired retrieval results and protocol](fusion/README.md)

## Trying HyDE when standard RAG abstains

We replayed one rule on archived answers. Return the dense MiniLM answer when available. When it abstains or produces invalid output, try HyDE and use its answer if available.

| Dataset | Dense token F1 | Fallback token F1 | Dense exact / 100 | Fallback exact / 100 | Dense abstentions | Fallback abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MuSiQue | 12.71% | 16.19% | 9 | 9 | 42 | 27 |
| QASPER | 33.22% | 38.87% | 19 | 21 | 12 | 1 |

Of the 26 additional answers, 20 earned positive token F1. Fallback gives the reader another attempt after a failed first answer, which accounts for part of the comparison. Invalid first responses accounted for 2.20 of the 3.48 F1 points gained on MuSiQue and 4.31 of the 5.64 points on QASPER. A retry on the same evidence would isolate the contribution of changing retrieval.

We also tried recovering a complete JSON object from each malformed first response. All 15 lacked the required abstention field, and zero were recoverable with that rule.

One accepted MuSiQue alias, the dollar sign, normalizes to an empty string in the official scorer. This awards an empty dense answer an exact match. Dropping that alias changes dense MuSiQue from 9 to 8 exact matches and leaves fallback at 9. All F1 scores are unchanged. [Fallback results and scoring sensitivity](fallback/results.md)

## What exact match misses

For each question we checked the paragraphs actually given to Gemma. “Reference present” means a complete accepted reference occurs as a contiguous sequence of normalized words within one paragraph body. The answer text follows the official scorer's normalization. A reference can be present in a prompt or a prediction even when the model reaches a different conclusion.

| Dataset and context | Questions with complete annotated support and reference present | Exact matches within that group | Abstentions within that group | Across all 100 predictions, contained a reference and missed exact match |
| --- | ---: | ---: | ---: | ---: |
| MuSiQue, raw HyDE | 43 | 4 | 9 | 25 |
| MuSiQue, annotated evidence only | 100 | 4 | 37 | 43 |
| QASPER, raw HyDE | 25 | 1 | 1 | 8 |
| QASPER, annotated evidence only | 41 | 1 | 8 | 14 |

Two raw MuSiQue outputs show why the distinction matters. Asked when West Virginia joined the Union, Gemma gave a sentence ending in the correct date, June 20, 1863. That sentence missed exact match. On a question whose accepted founder was Peter Morton, Gemma mentioned both founders and then concluded Isaac Tigrett. Searching the prediction for the reference would give that answer credit too.

Removing bracketed inline citation markers alone changed raw MuSiQue from 6 to 7 exact matches. The other three rows retained their original exact-match totals. This leaves both answer wording and genuinely unresolved questions to investigate. [Question-level audit](reader_audit.csv) · [Reproduction script](reader_audit.py)

We also inspected the separate citations field. On MuSiQue, Gemma gave an answer on 34 raw-HyDE questions where all annotated evidence was in its context. It cited the complete annotated set on just 2 of those 34. With only annotated evidence supplied, it cited the full set on 3 of 63 answered questions. The corresponding QASPER figures were 39/53 and 62/85. This measures which paragraphs Gemma credited. It cannot establish which paragraphs it used internally.

## Two experiments worth carrying forward

1. **Does the reader follow a changed fact?** Start from a multi-hop question with one unambiguous answer-bearing sentence. Prepare a paired fictional copy with one date or name changed consistently. Keep the bridge facts and question fixed. Add a matched edit to an irrelevant paragraph. Measure how often the answer follows the edited evidence and how often the irrelevant edit also flips it. Review eligible cases before generation to exclude conflicting evidence.
2. **Can the reader tell when one link is missing?** Remove one annotated bridge paragraph and replace it with a distractor of comparable length. In a control, replace a distractor with another distractor. Blind the grader to the condition and check that the edited problem really lacks an alternate evidence chain. Compare answer correctness, supported citations and appropriate abstentions.

For confirmation, freeze the retrieval rule, prompts, answer scores and comparisons before running the reserved development sets. Use the same answer reader and compute budget for systems compared side by side. Report QASPER uncertainty by paper and MuSiQue results by hop count.

## Fresh GPU experiments

[Verified paired reader results](gpu-results.md)
