# Independent five-passage reranking

This comparison uses the existing development and confirmation slices. Each slice contains 60 MuSiQue and 60 QASPER questions. For every question, the reranker and Jev choose five of the same ten MiniLM retrieval results. The original confirmation slice was collected for Jev versus the first five. Its earlier results were available when this comparison began.

The reranker is the official FP32 ONNX export of `cross-encoder/ms-marco-MiniLM-L6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Each pair contains the question and a passage formed by joining its title and body with a newline. We score up to 512 WordPiece tokens including special tokens, rank by descending logit, and break ties using retrieval order. The reader gets the full original text of the selected passages in retrieval order. The selector uses only the question and candidate passages. [Pinned model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)

`selections.jsonl` contains the cohort, dataset, question ID and five zero-based positions in the frozen export's ten-element `context` list. `scores.jsonl` records the ten paragraph IDs, model logits, token counts before and after truncation, and the five selected IDs. `provenance.json` records the model, code and input hashes and the observed logits for the two public model-card examples.

`score_support.py` converts the selected positions back to original paragraph indices. A selection has complete support when it includes every paragraph in any one annotated evidence set. Recall is the largest recovered fraction across those sets. The script reproduces the archived Jev and first-five scores per question before computing comparisons. Each nominal 95% paired interval uses 20,000 cluster resamples with seed 9137 and the study's existing groups. MuSiQue groups questions with shared subquestions. QASPER groups questions by paper. [Original validation protocol](../../validation/protocol.md)

## Complete support

Each row contains 60 questions. The difference is Jev minus reranker in percentage points. The last two columns count questions where only one selector retained a complete evidence set. [Summary](summary.json) · [Per-question outcomes](per_question.jsonl)

| Cohort | Dataset | First five | Reranker | Jev | All ten | Difference [95% interval] | Jev only | Reranker only |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Development | MuSiQue | 11 | 10 | 28 | 32 | +30.0 [+18.6, +42.3] | 18 | 0 |
| Confirmation | MuSiQue | 18 | 19 | 34 | 36 | +25.0 [+13.0, +38.3] | 15 | 0 |
| Development | QASPER | 26 | 32 | 33 | 34 | +1.7 [0.0, +5.3] | 1 | 0 |
| Confirmation | QASPER | 23 | 32 | 36 | 37 | +6.7 [−1.5, +15.0] | 5 | 1 |

Jev retained complete support more often than independent reranking on both MuSiQue slices. All 1,200 MuSiQue pairs fit within the 512-token limit. The advantage appeared at every annotated hop count. On confirmation, Jev and the reranker respectively retained complete evidence on 16 versus 10 two-hop questions, 11 versus 6 three-hop questions, and 7 versus 3 four-hop questions. Each stratum contains 20 questions.

On QASPER, the reranker already retained complete evidence on 32 of the 34 development questions and 32 of the 37 confirmation questions whose ten candidates contained a complete set. Both intervals for Jev's incremental QASPER gain include zero. Four confirmation QASPER passages exceeded 512 tokens. They belonged to four questions, one of which contributed a Jev-only complete set. The remaining 1,196 QASPER pairs fit within the limit. [Token counts and logits](scores.jsonl)

## Reproduce

From this directory, run the following with Python 3.12 in an environment where the recorded dependencies can be installed. Model retrieval is the only network step after dependency installation. CPU inference uses three intra-operation threads.

```powershell
python -m pip install numpy==1.26.4 onnxruntime==1.23.2 tokenizers==0.21.4
python -B fetch_model.py
python -B rank.py
python -B score_support.py
```
