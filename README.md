# Constraint-Aware RAG with Jev-Guided Hypothetical Documents and Evidence Selection

Can a decision model help a question-answering system find all the evidence it needs? We test Jev at two points where evidence can go missing. Before retrieval, HyDE generates passages to guide the search. **Stage A** uses Jev to check whether those passages preserve the details of the original question. After retrieval, **Stage B** uses Jev to choose source passages that together support an answer.

![A question flows through hypothesis generation, Jev’s alignment check, source retrieval, and evidence selection to a reader that answers with citations or abstains. A dashed path retrieves sources directly from the question.](docs/architecture.png)

*Figure 1 from the report. We evaluated the two Jev decisions separately on MuSiQue and QASPER. The dashed path shows how we tested evidence selection using the original question for retrieval.*

## Confirmation results

Jev and the rerankers each selected five of the same ten dense candidates. On MuSiQue, Jev
kept a complete annotated support set for **34 of 60** questions, ahead of BGE (24) and the
first five retrieved passages (18). On QASPER, Jev covered 36 questions and BGE covered 32.
BM25 retrieved a complete set on 3 MuSiQue questions and 25 QASPER questions when run over
the same full candidate pools. [Matched sparse and dense retrieval results](experiments/retrieval-comparison/README.md)

![Questions with complete evidence for four passage-selection methods on MuSiQue and QASPER](results/final/evidence.png)

With the 3B reader, Jev gained **6.84 answer-F1 points** over BGE on MuSiQue (95% interval
+1.97 to +12.46). Exact matches rose from zero to two. On QASPER, both produced three exact
matches and the F1 difference was close to zero. The dashed line marks equal mean F1.

![Paired answer-F1 differences for two Qwen reader sizes, with 95% intervals](results/final/answer-f1.png)

[Replay the Qwen comparisons and README charts](results/final/README.md#reproduce-the-results) ·
[Inspect the question-level scores](results/final/confirmation.csv) ·
[Read the retrieval milestone](docs/results.md)

## Report-to-code guide

The paper evaluates two decisions on different workloads. Section 4.1 uses 100 **training** questions per benchmark to test Jev's HyDE alignment check. Section 4.2 is an exploratory **GPT-4.1 mini** experiment. The Jev selection and reader comparisons in Sections 4.3–4.5 use **60 development questions per benchmark**. These experiments do not measure the combined effect of both Jev stages on fresh questions.

| Paper location | Implementation | Evidence or replay |
| --- | --- | --- |
| Sections 2–3, Figure 1: two-stage architecture | [`hyde.main`](src/hyde_align/hyde.py) generates hypotheses. [`stage_a.judge` and `main`](src/hyde_align/stage_a.py) score and filter them. The [milestone `HydeRetriever`](https://github.com/Shadibuchanan/hyde-align/blob/9dc173e6c73febdfb0e7d18483685bfad68041a2/src/hyde_align/dense.py) embeds retained hypotheses; the [milestone runner](https://github.com/Shadibuchanan/hyde-align/blob/9dc173e6c73febdfb0e7d18483685bfad68041a2/src/hyde_align/runner.py) connects it to retrieval. [`selector_request`, `select_context` and `reader_prompt`](experiments/decision-pipeline/pipeline.py) implement the source-selection path. | Figure 1 is the architecture diagram in the report's LaTeX. The [decision replay](experiments/decision-pipeline/README.md) checks 120 Jev requests and 240 reader prompts. |
| Section 3: source pools and evidence labels | [MuSiQue `load_records` and `inference_view`](src/hyde_align/data.py) and [QASPER `load_records` and `find_paragraph`](src/hyde_align/qasper.py) prepare chunks and map annotations. | [Frozen pool preparation, data sources and download instructions](experiments/retrieval-comparison/README.md) |
| Section 4.1, Figures 2–3: HyDE with and without Stage A | The generator and judge above use the same cached hypotheses for both arms. | [Milestone values used to plot recall and filter decisions](experiments/milestone/README.md). These are historical aggregates. |
| Section 4.2: GPT selection after filtered HyDE | The archived [GPT selector](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/panel/evidence_selector.py) and [retrieval evaluator](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/panel/evaluate.py) compare two choices of five passages from the same pool. | [Retrieval results](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/panel/summary.json) and [Gemma reader results](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/panel-reader/7430565/summary.json) for the filtered-HyDE arm. |
| Section 4.3, Table 1: matched retrieval | [`bm25`](src/hyde_align/retrieval.py), [`DenseRetriever`](src/hyde_align/dense.py) and [`evaluate`](experiments/retrieval-comparison/evaluate.py) compare BM25, dense first five and Jev. [`rank`](experiments/decision-pipeline/rerank.py) scores both cross-encoders on the dense top ten. | [Table 1 summary](experiments/retrieval-comparison/summary.json), [per-question retrieval](experiments/retrieval-comparison/per_question.jsonl) and [reranker results](results/final/summary.json) |
| Section 4.3, Figure 4: MuSiQue by hop count | [`plot_hops.py`](experiments/retrieval-comparison/plot_hops.py) groups the paired records by annotated hop count. | [Plot command](experiments/retrieval-comparison/README.md) and [paper figure](experiments/retrieval-comparison/hop-coverage.png) |
| Section 4.4: Gemma confirmation and Qwen Table 2 | Gemma used the archived [reader](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/confirmation/answers.py) and [PACE job configuration](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/confirmation/reader.sbatch). Qwen scores and paired bootstrap intervals come from [`score_question` and `summarize`](results/final/reproduce.py). | [Gemma scores and intervals](https://github.com/Shadibuchanan/hyde-align/blob/023801a0b03591a067c8f2582b7613b0d922cf0a/runs/ice-9dc173e/decision-study/confirmation/results.md), [Qwen Table 2 summary](results/final/summary.json) and [Qwen replay instructions](results/final/README.md#reproduce-the-results) |
| Sections 4.4–4.5, Figure 5 and worked examples: answers and citations | [`resolve_answer`](experiments/answer-provenance/replay.py) maps emitted labels to source passages. Figure 5 groups those answers by whether Jev selected a complete evidence set. | [Recreate the Figure 5 counts](experiments/answer-provenance/README.md#figure-5-in-the-final-report), [raw and source-linked answers](experiments/answer-provenance/answers.jsonl) and [source text](experiments/answer-provenance/sources.jsonl) |
| Sections 4.6 and 5: cost and failure analysis | [`pipeline.verify`](experiments/decision-pipeline/pipeline.py) totals Stage B input tokens and compares selection labels before and after a display rotation. | [Stage A timings and token counts](experiments/milestone/README.md), [Stage B decision records](experiments/decision-pipeline/decisions.jsonl) and [32 paired rotations](experiments/decision-pipeline/rotation.jsonl) |

**Contributions.** The project code implements benchmark adapters, question-local indexing,
token-window pooling, the Jev subset request and fallback, reader prompts, citation resolution
and evaluation. The sparse scorer uses `rank-bm25`. Sentence Transformers supplies the pretrained
MiniLM encoder. ONNX Runtime runs the pretrained MiniLM and BGE rerankers. TypeSafe serves Jev.
llama.cpp runs the pretrained Qwen weights. The team did not train any of those models.

## AI usage

OpenAI Codex helped develop and debug four components that include AI-generated code:
[passage selection](experiments/decision-pipeline/), [retrieval evaluation](experiments/retrieval-comparison/),
[citation checks](experiments/answer-provenance/), and [scoring and plotting](results/final/reproduce.py).
Codex also helped run experiments, interpret results, and draft the report. We used Claude to
check the submission against the rubric.

All 40 baseline tests passed. An offline replay reproduced the retrieval and answer scores,
citation traces, and charts from the saved data.

## Local retrieval experiment

Requires Python 3.11 or newer. The package pins `rank-bm25==0.2.2` and
`numpy==1.26.4`; the test extra pins `pytest==8.3.5`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install ".[test]"
.venv\Scripts\python -m pytest -q
```

Install the dense extra for actual MiniLM inference:

```powershell
.venv\Scripts\python -m pip install ".[dense,test]"
```

The tested stack pins PyTorch 2.6.0, Sentence Transformers 4.1.0,
Transformers 4.51.3, Hugging Face Hub 0.30.2, tokenizers 0.21.4, and
safetensors 0.8.0. The tested local CUDA wheel is `torch==2.6.0+cu124`;
install it from `https://download.pytorch.org/whl/cu124` if GPU support is needed.
CPU is the default and does not require CUDA.

Place the native `musique_ans_v1.0_train.jsonl` from the
[MuSiQue release](https://github.com/StonyBrookNLP/musique) under `data/`.
Retain a `data/source-provenance.json` JSON object with acquisition URL, revision,
download date, and any release-verification limitations. The runner hashes the
actual input bytes. A local filename alone does not establish official origin:
identify an unofficial mirror as such if the author archive is inaccessible.
No paid inference service or answer-generation model is needed.

Freeze the 100-question sample and evaluate its first three questions:

```powershell
.venv\Scripts\python -m hyde_align --input data/musique_ans_v1.0_train.jsonl --provenance data/source-provenance.json --output runs/bm25-smoke --smoke-size 3
```

The runner first audits all records, excludes malformed/ineligible records,
then samples with seed 42 after stable question-ID ordering: 34 two-hop, 33
three-hop, and 33 four-hop questions. It saves the full manifest before scoring.
`frozen-prefix-3-smoke` is a named smoke subset, not the full comparison. Its
first three questions are two-hop because manifest order follows hop strata.
The full manifest estimates this balanced mixture, not the release's natural
hop distribution. A stratum shortfall stops the run; no smaller replacement
sample is silently used.

Replay the frozen sample into a **new** directory, omitting `--smoke-size` to
evaluate all 100 questions:

```powershell
.venv\Scripts\python -m hyde_align --input data/musique_ans_v1.0_train.jsonl --manifest runs/bm25-smoke/manifest.json --output runs/bm25-full
```

`--strata 2:1` supports small fixtures and explicitly revised protocols;
`--seed` controls new manifests. Replays use and validate the saved seed, strata,
source hash, selected IDs/order, and record hashes. Existing run directories
cannot be overwritten. The CLI exits with status 1 for incomplete experiments.

BM25 Okapi uses k1=1.5, b=0.75, epsilon=0.25 and question-local corpus statistics.
The lexical tokenizer is lowercase Unicode `[^\W_]+`: punctuation and underscores
separate tokens; there is no stemming or stopword removal. Titles are retained
as provenance and omitted from indexed text. The library's IDF is
`ln(N-df+0.5) - ln(df+0.5)`; negative values are replaced with epsilon times the
mean raw IDF, which can itself be negative. The exact convention follows the
[pinned library source](https://github.com/dorianbrown/rank_bm25/blob/0.2.2/rank_bm25.py).
An entirely tokenless pool gets zero scores. Ties use the original numeric
paragraph index. Duplicate text never merges distinct paragraph identities.

Each output directory contains:

- `manifest.json`, `audit.json`: frozen IDs/order, source identity, strata,
  validation exclusions, and observed candidate counts.
- `rankings.jsonl`, `per_question.jsonl`: full paragraph rankings, scores, gold
  support indices, and Recall@5/10 plus complete-support coverage@5/10.
- `summary.json`, `results.md`: macro-averages with actual denominator and
  per-hop scores in the JSON. Scores use fractions. Candidate Recall@20 is a
  supplied-context integrity ceiling of 1.0.
- `candidates.jsonl`, `questions.jsonl`: original texts/titles, scoped paragraph
  identities and content hashes for tracing the saved rankings.
- `config.json`, `metadata.json`, `reproduce.json`, `failures.json`: configuration
  and input hashes, software/code versions, timings, replay arguments and errors.

Empty, partial, duplicate, out-of-scope or nonfinite rankings make the run
incomplete. Failed questions remain in diagnostic aggregates with zero scores;
`results.md` refuses to present a completed table. Correct the failure and replay
the same manifest. Raw input, downloaded weights, caches, and run artifacts are
ignored by Git.

## MiniLM comparison and replay

Run both methods on exactly the previously frozen three-question smoke slice:

```powershell
.venv\Scripts\python -m hyde_align --input data/musique_ans_v1.0_train.jsonl --provenance data/source-provenance.json --manifest runs/bm25-smoke/manifest.json --output runs/dense-smoke --smoke-size 3 --methods bm25,dense --device cpu --embedding-cache .cache/embeddings
```

This downloads `sentence-transformers/all-MiniLM-L6-v2` at pinned commit
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Model and tokenizer use the same
revision. `--model-cache` changes the Hugging Face download-cache location;
`--model-revision` accepts a full commit SHA, never a moving branch such as `main`.
Use `--device cuda` for the tested RTX 4070 path. `--batch-size` defaults to 32.
Omit `--smoke-size` only when ready to evaluate the full 100-question manifest.

An existing local model can be used offline with
`--model-path .cache/models/all-MiniLM-L6-v2`. This directory must include
`download-manifest.json` with `model`, `revision`, and `files` entries containing
each relative `name` and `sha256`. Required files include weights, tokenizer,
model and Sentence Transformers configuration, module list and pooling config.
Every listed file checksum and the declared revision are verified before loading.
The model manifest establishes downloaded file identity; preserve its acquisition
record as well. The project's smoke uses a verified native-format MuSiQue mirror:
the author Google Drive archive was quota-blocked, and byte equality with that
archive remains unverified. This limitation is retained in each run's provenance.

Paragraphs are tokenized once without truncation or title prefixes. Non-overlapping
windows contain at most 220 content token IDs; required special tokens are added
and the complete input must fit MiniLM's 256-token sequence limit. Those exact IDs
go through the Sentence Transformers Transformer/Pooling/Normalize pipeline;
there is no decode-and-retokenize step. Each window vector is normalized, vectors
are averaged with equal window weights, and the paragraph vector is normalized.
Exact float32 cosine ranks the original candidate paragraphs. Query overflow,
tokenless input, invalid/nonfinite output and zero-norm vectors explicitly fail
the run. A short final window has the same centroid weight as a full window.

`dense_windows.jsonl` records source text hashes, paragraph/query identities,
token ranges, exact content IDs, source character offsets and encoded lengths.
A query has a null paragraph identity. Token offsets refer to the full source
tokenization; whitespace and tokenizer-normalized characters need not each own
a token. Original text remains in `candidates.jsonl` and `questions.jsonl`.

Replay with the same manifest, methods, device, batch size and revision into a
new output directory. `--embedding-cache` permits reuse keyed by static encoder
configuration (including revision and numerical settings), source-text hash,
token range and exact prepared IDs. Cached arrays are loaded without pickle and
validated before ranking. `config.json` and its hash exclude cache locations,
cache hits, timings and other mutable runtime observations. `metadata.json`
separates model loading, tokenization, encoding, cache I/O, ranking and evaluation;
it records actual device, dtype and package versions. A warm replay can still
load the model/tokenizer, so total runtime is not encoding latency. CPU and GPU
have separate cache identities, and floating-point scores may differ slightly
across hardware. `reproduce.json` records all dense CLI settings.

The public Python interface is `from hyde_align import run_experiment` with the
same input/output, seed, strata, manifest, smoke-size and provenance options.
An optional `methods={name: callable}` mapping provides an inference-only
`RetrievalInput(question_id, question, candidates)`; each immutable candidate
has `idx`, scoped `paragraph_id`, and `text`. A callable returns all `(idx, score)`
pairs and may expose a JSON-serializable `metadata` attribute (read after the run)
for model revisions, device, cache use and preprocessing timings. An optional
`configuration` attribute provides static configuration; otherwise the runner
snapshots `metadata` before retrieval. Answers,
aliases, support labels, titles and decomposition never enter this interface.

Built-in methods can instead be selected with `methods=("bm25", "dense")`, using
the CLI's model/device/cache options as keyword arguments. Fast runner tests
inject the external encoder through `dense_encoder`: it supplies `metadata`,
`max_seq_length`, `tokenize(text) -> (ids, source_offsets)`,
`add_special_tokens(ids)`, and `encode_token_ids(sequences) -> vectors`.
Those controlled fixtures are distinct from actual-model smoke artifacts.
