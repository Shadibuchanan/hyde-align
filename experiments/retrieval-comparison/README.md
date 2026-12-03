# Matched retrieval on the two confirmation sets

Each method returns five paragraphs per question. BM25 and MiniLM rank all 20 supplied
MuSiQue paragraphs or all paragraphs and captions of the QASPER paper. QASPER has 18–95
candidates per question. Jev selects five of the ten highest-ranked MiniLM passages. All
three methods use the same paragraph boundaries and source indices within each question.

| Dataset (60 questions each) | BM25 recall / complete | MiniLM recall / complete | MiniLM + Jev recall / complete |
| --- | ---: | ---: | ---: |
| MuSiQue | 43.47% / 3 | 64.72% / 18 | 81.39% / 34 |
| QASPER | 49.37% / 25 | 44.96% / 23 | 65.38% / 36 |

Recall@5 divides the number of gold paragraphs returned by the size of the annotated set,
then averages across questions. Where a question has multiple acceptable sets, score against
the best-matching one. Complete@5 counts questions for which the top five contain an entire
acceptable set.

## Reproduce

Use the baseline environment described in the [repository README](../../README.md) or run
the following in a Python 3.11 environment from the repository root.

```sh
python -m pip install numpy==1.26.4 rank-bm25==0.2.2
python experiments/retrieval-comparison/evaluate.py --output runs/retrieval-check
git diff --no-index -- experiments/retrieval-comparison/summary.json runs/retrieval-check/summary.json
```

[evaluate.py](evaluate.py) invokes the project's
[BM25 implementation](../../src/hyde_align/retrieval.py), passes only question and candidate
text to the ranker, and joins the saved dense and Jev selections from the
[final observations](../../results/final/observations.jsonl) by dataset and question ID.
Original text is ranked without titles, stemming or stopword removal. The baseline breaks
score ties by paragraph index. The [per-question results](per_question.jsonl) retain every
selected index and score. [summary.json](summary.json) records the macro averages,
denominators and the SHA-256 of the uncompressed input.

[pools.json.gz](pools.json.gz) holds the complete source pools for these questions, including
verbatim titles for citation replay. QASPER papers shared by multiple questions appear once.
To rebuild it, put the two native dev files in one directory and run
`python experiments/retrieval-comparison/prepare.py PATH_TO_DEV_FILES`.
[prepare.py](prepare.py) checks the original file hashes, selects the measured question IDs,
and validates their gold sets against the saved experiment. Use the [QASPER v0.3 release](https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz)
and the [pinned MuSiQue-Ans v1.0 native-format mirror](https://huggingface.co/datasets/dgslibisey/MuSiQue/resolve/763b65f844118a148e92bb88e7de5cb191b4c5dc/musique_ans_v1.0_dev.jsonl).

To rebuild Figure 4 of the paper, run `python experiments/retrieval-comparison/plot_hops.py`
from the repository root using the plotting environment in [the final replay instructions](../../results/final/README.md#reproduce-the-results).
