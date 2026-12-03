# BM25 and MiniLM retrieval results

For the decision-model experiments, see the [Jev study](../runs/ice-9dc173e/decision-study/results.md)
and the [final comparison against BGE and ordinary retrieval](../runs/ice-9dc173e/decision-study/overnight/closing-report.md).

Both methods completed the same frozen 100 MuSiQue-Ans v1.0 training questions
without failures. These are retrieval measurements, not answer-quality scores.

| Method | Recall@5 | Recall@10 | Complete-support@5 | Complete-support@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 42.75% | 62.08% | 9.00% | 25.00% |
| MiniLM | 54.50% | 70.75% | 20.00% | 37.00% |

Recall is the fraction of annotated supporting paragraphs retrieved. Complete
support is one only when all annotated supporting paragraphs are retrieved.
Both are macro-averaged over questions at cutoffs 5 and 10.

## Common setup

- Seed 42, stable ID ordering, and sampling without replacement: 34 two-hop,
  33 three-hop, and 33 four-hop questions. Of 19,938 source records, 21 with
  fewer than 20 candidates were excluded before sampling; none were dropped
  after evaluating either method.
- Both methods rank the same 20 supplied paragraphs for each question. Titles
  are excluded from retrieval text; answers, support labels, and decomposition
  content are excluded from inference inputs.
- BM25 Okapi uses `rank-bm25==0.2.2`, k1=1.5, b=0.75, epsilon=0.25, lowercase
  Unicode word tokens, and question-local statistics.
- MiniLM uses `sentence-transformers/all-MiniLM-L6-v2` at revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Non-overlapping windows contain
  at most 220 content tokens. Normalized window vectors are averaged equally
  and normalized again for paragraph cosine ranking; no silent truncation.
- Exact score ties use the original numeric paragraph index. The measured
  full run used an RTX 4070 with float32 embeddings; CPU smoke testing also passed.

## Interpretation and limitations

MiniLM scored higher on all four aggregate metrics, but still missed at least
one annotated support in 63 of 100 top-ten results. Neither method retrieved
every support in the top five for any of the 33 four-hop questions.

This balanced training mixture does not estimate the release's natural hop
distribution or held-out performance. Supplied candidate pools are not
full-corpus retrieval. Candidate Recall@20 is 100% by construction, not an
improvement. No statistical-significance or answer-quality claim follows.

The author download was quota-blocked. The pinned unofficial mirror matched
other mirrors, but byte equality with the author archive remains unverified.
The [manifest](../results/milestone-100/manifest.json) records the acquisition
URL, source checksum, sampling seed, question IDs, and content hashes.

## Evidence and reproduction

[Saved evidence](../results/milestone-100/) includes complete rankings,
unrounded per-question metrics, overall/per-hop summaries, configuration,
dataset audit, and the independent validation record. All 40 runner tests
passed; independent source/token-coverage checks passed. The frozen replay
matched all rankings and scores exactly (declared score tolerance: 1e-6).
Full runtime and token-window logs remain local under `runs/`.

Follow the [README](../README.md) to install dependencies and acquire the
training data. Evaluate both methods on the saved manifest into a new folder:

```powershell
.venv\Scripts\python -m hyde_align --input data/musique_ans_v1.0_train.jsonl --manifest results/milestone-100/manifest.json --output runs/comparison-new --methods bm25,dense --device cpu --embedding-cache .cache/embeddings/comparison-new
```

Use `--device cuda` for a compatible GPU installation. To check replay, repeat
with the same settings and cache, a new output directory, and the manifest
saved by the first run. Across devices, compare ranks and metrics and allow
small floating-point score differences rather than requiring identical bytes.
