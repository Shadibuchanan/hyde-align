# PACE ICE retrieval experiments

On the first 32 frozen MuSiQue questions, OpenAI filtering raised HyDE's nDCG@10 from 0.6067 to 0.6154. Supporting evidence ranked better on three questions and tied on 29. Complete top-ten coverage stayed at 19 of 32. The full frozen training samples each contain 100 questions.

The full comparison report collects the verified retrieval and answer scores from ICE as each dataset finishes. [Full training-set results](full-results.md)

## First 32 MuSiQue questions

| Method | Recall@5 | All support@5 | Recall@10 | All support@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 | 51.56% | 7/32 | 67.19% | 13/32 | 0.5841 |
| MiniLM | 62.50% | 14/32 | 79.69% | 19/32 | 0.6553 |
| Raw HyDE | 64.06% | 14/32 | 75.00% | 19/32 | 0.6067 |
| OpenAI-filtered HyDE | 64.06% | 14/32 | 75.00% | 19/32 | 0.6154 |

These were the first two completed 16-question batches selected by manifest order before examining scores. All are two-hop training questions. The CPU fallback used the pinned Gemma weights in float32 and generated three passages per question. GPT-4.1 mini dropped 15 of 96 passages. Two questions fell back to their original question text because all three passages failed the filter. Recall and complete-support coverage at both cutoffs were identical before and after filtering on every question. nDCG rewards supporting paragraphs that appear earlier in the ranking. The 32-question checkpoint overlaps the smaller pilot on three question IDs, with separate generations. Its paired results and judgment decisions are in `progress32/`.

## Full training baselines

| Dataset | Retriever | Recall@5 | Recall@10 | All support@5 | All support@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| MuSiQue | BM25 | 42.75% | 62.08% | 9% | 25% |
| MuSiQue | MiniLM | 54.50% | 70.75% | 20% | 37% |
| QASPER | BM25 | 37.73% | 60.48% | 32% | 52% |
| QASPER | MiniLM | 43.17% | 62.25% | 37% | 53% |

Recall measures the fraction of annotated supporting paragraphs retrieved. All support counts questions for which the retriever found a complete annotated evidence set. Each question gets equal weight. QASPER accepts the best matching annotated evidence set for each metric. The MuSiQue runs reproduced the four published aggregate metrics for each method. [Merged baseline PR](https://github.com/Shadibuchanan/hyde-align/pull/1)

The source snapshot was `9dc173e6c73febdfb0e7d18483685bfad68041a2` on `milestone-pipeline`. Both training files matched their manifest SHA-256. The run passed 41 repository tests. All four retrieval runs completed with zero failures. An independent scorer checked all 400 question-method rankings against the saved gold sets. [Source snapshot](https://github.com/Shadibuchanan/hyde-align/tree/9dc173e6c73febdfb0e7d18483685bfad68041a2)

On MuSiQue, MiniLM found a complete top-ten support set on 20 questions BM25 missed and lost it on eight questions BM25 covered. On QASPER those counts were 15 gains and 14 losses. The frozen MuSiQue input comes from the mirror named in the original manifest. Its checksum establishes reproducibility against that mirror. Equality with the unavailable author archive remains unverified.

The original MuSiQue artifacts also matched at the ranking level. For both methods, every question had the same full paragraph order on ICE and in PR 1. BM25 scores matched exactly. The largest absolute MiniLM score difference between the ICE CPU and the published GPU run was 0.000000447.

## OpenAI judge pilot

The pilot used the first three frozen training IDs from each dataset. All three MuSiQue examples are two-hop questions. Gemma 3 4B at the branch's pinned revision generated three passages per question through Transformers on CPU in bfloat16. The seeds were 42, 43 and 44, temperature was 0.7, and each passage had a 256-token limit.

GPT-4.1 mini snapshot `2025-04-14` scored each passage on the branch's five checks. The four required checks cover entities, comparisons, restrictions and experiment conditions. A score at or below 0.3 on any of these removes the passage. Answer type is diagnostic. Scores are OpenAI rubric judgments. The experiment did not calibrate them against Jev.

| Dataset | Judged | Dropped | Ranked questions that changed | Raw HyDE Recall@5 | Filtered Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MuSiQue | 9 | 2 | 1 of 3 | 66.67% | 66.67% |
| QASPER | 9 | 0 | 0 of 3 | 66.67% | 66.67% |

Both dropped passages came from the same MuSiQue question and failed the entity check. Eleven of its twenty candidate paragraphs changed position. One supporting paragraph stayed at rank 3 and the other moved from rank 15 to rank 14, outside both cutoffs. In a separate synthetic control, the judge kept the passage comparing the requested lakes and dropped one comparing different lakes on a different property.

The pilot tests whether the filter can change a ranking. Six questions provide little information about the size or direction of a retrieval effect across either dataset. The two frozen 500-question development sets were reserved for held-out evaluation.

## Evidence

The `baselines/` and `pilot/` directories contain the manifests, per-question metrics, rankings, failures and configurations. Run `verify_retrieval.py` with one or more retrieval output directories to recompute all six retrieval metrics. The `pilot-*-openai/` directories contain the individual decisions, scores and API token usage. PACE scratch holds the complete run artifacts under `~/scratch/hyde-align/milestone-9dc173e/runs/`.
